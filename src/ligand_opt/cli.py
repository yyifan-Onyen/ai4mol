from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import experimental
from .agent_policy import DEFAULT_ROUNDS
from .benchmark_data import available_benchmark_targets, prepare_benchmark, task_profile
from .benchmark_download import DATA_ROOT, fetch_benchmark
from .chemistry import assess, atom_table
from .codex_harness import DEFAULT_CODEX_MODEL, check_local_codex
from .data import (
    curate_assays,
    evaluate_ranking,
    fetch_chembl,
    fetch_demo,
    make_task,
    read_csv,
    split_assays,
    write_csv,
)
from .docking import dock, pocket_context
from .dockq_assessment import assess_dockq
from .evidence import Evidence
from .literature import PROVIDERS, lookup_citation
from .mcp_tools import enabled_tools
from .models import load_task
from .openai_api import AGENT_MODELS
from .reassessment import EXECUTABLES, predictor_runtime, reassess
from .runner import METHODS, benchmark, run_task
from .target_references import bind_reference, prepare_references, reference_index
from .utils import redact, source_sha256, versions, write_json


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Protein-conditioned ligand optimization")
    sub = root.add_subparsers(dest="command", required=True)
    agent = sub.add_parser("agent", help="Run a molecular task with an adaptive MCP tool registry and reflection")
    agent.add_argument("task", help="A molecular YAML file or the prepared crbn_yy1 task")
    agent.add_argument("--memory-root",type=Path, help="Use a separate memory bank under this directory")
    agent.add_argument("--goal", help="Task objective in natural language")
    agent.add_argument("--data-root", type=Path, default=DATA_ROOT)
    agent.add_argument("--output", type=Path)
    agent.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                       help="Maximum evaluation rounds, with early stopping (default: %(default)s)")
    agent.add_argument("--calls", type=int, default=10)
    agent.add_argument("--fresh-budget", type=int, default=2)
    agent.add_argument("--model", choices=AGENT_MODELS, help="Opt into metered OpenAI inference")
    plan = sub.add_parser("experiment-plan", help="Freeze a submitted ligand and paired control")
    plan.add_argument("run", type=Path)
    plan.add_argument("--assay-id", required=True)
    plan.add_argument("--endpoint", required=True, choices=experimental.ENDPOINTS)
    plan.add_argument("--simulated", action="store_true", help="Mark test inputs and descendants")
    plan.add_argument("--pairs", required=True, type=int)
    plan.add_argument("--min-fold", required=True, type=float)
    plan.add_argument("--output", required=True, type=Path)
    feedback = sub.add_parser("experiment-review", help="Review paired results and prepare the next task")
    feedback.add_argument("directory", type=Path)
    feedback.add_argument("--results", required=True, type=Path)
    feedback.add_argument("--source", required=True, type=Path)
    feedback.add_argument("--output", required=True, type=Path)
    paper = sub.add_parser("paper", help="Look up one public citation by PubMed ID")
    paper.add_argument("provider", choices=PROVIDERS)
    paper.add_argument("pmid")
    prepare_glue = sub.add_parser(
        "prepare-glue", help="Prepare public 7U8F/YY1 inputs and MMseqs2 alignments"
    )
    prepare_glue.add_argument("--data-root", type=Path, default=DATA_ROOT)
    glue = sub.add_parser("glue", help="Run the molecular agent on the CRBN–X–YY1 task")
    glue.add_argument("--data-root", type=Path, default=DATA_ROOT)
    glue.add_argument("--output", type=Path, help="Empty run folder")
    glue.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                      help="Maximum evaluation rounds, with early stopping (default: %(default)s)")
    glue.add_argument("--calls", type=int, default=10, help="Maximum decisions per episode")
    glue.add_argument("--fresh-budget", type=int, default=2, help="New GPU ensembles per episode, 0 for cache only")
    glue.add_argument("--plan-only", action="store_true",
                      help="Read-only inventory of verified and missing predictions for --panel")
    policy = glue.add_mutually_exclusive_group()
    policy.add_argument("--model", choices=AGENT_MODELS, help="Explicit metered OpenAI inference")
    policy.add_argument("--local", action="store_true", help="Offline local Qwen inference (default)")
    policy.add_argument("--panel", type=Path, help="Reuse a completed, matching molecular run")
    design = sub.add_parser("design", help="Start a local design from one target")
    design.add_argument("target", help="PDB ID, UniProt accession, benchmark name or .pdb file")
    design.add_argument("--data-root", type=Path, default=DATA_ROOT)
    design.add_argument("--output", type=Path, help="New run folder, auto-created by default")
    design.add_argument("--references", type=Path, help="Matching frozen target snapshot")
    design.add_argument("--assays", type=Path, help="Matching split CSV for train-only review")
    design.add_argument("--no-evidence", action="store_true", help="Disable archive lookups")
    design.add_argument("--seed", type=int, default=2026)
    design.add_argument("--strategy", choices=("funnel", "guided", "iterative"), default="funnel")
    design.add_argument("--edit-policy", type=Path,
                        help="Use a verified RSI release directory or an explicit policy JSON for iterative search")
    design.add_argument("--search-dockings", type=int, help="First pass including baseline (funnel and iterative 17, guided 5). Selection and review are separate.")
    studio = sub.add_parser("studio", help="Serve the local design workspace on loopback")
    studio.add_argument("--data-root", type=Path, default=DATA_ROOT)
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--web-root", type=Path, default=Path(__file__).resolve().parents[2] / "ligopt-studio")
    project = sub.add_parser("review-project", help="Review a Studio brief with an optional archive")
    project.add_argument("brief", type=Path)
    archive = project.add_mutually_exclusive_group()
    archive.add_argument("--run", type=Path, help="Completed local run to audit and match")
    archive.add_argument("--library", type=Path, help="Find a single matching run in this folder")
    project.add_argument("--assays", type=Path, help="Original split CSV bound to that run")
    project.add_argument("--output", type=Path, required=True, help="New local Studio project JSON")
    report = sub.add_parser("export-report", help="Audit a completed run for the web viewer")
    report.add_argument("run", type=Path)
    report.add_argument("--assays", type=Path, help="Original split CSV for leakage checks")
    report.add_argument("--output", type=Path, required=True)
    bundle = sub.add_parser("export-bundle", help="Audit a reviewed MCP run and write offline HTML, PDF, CSV and SDF")
    bundle.add_argument("run", type=Path)
    bundle.add_argument("--assays", type=Path, help="Original split CSV for leakage checks")
    bundle.add_argument("--output", type=Path, required=True, help="New report directory")
    doctor = sub.add_parser("doctor", help="Check the local environment")
    checks = doctor.add_mutually_exclusive_group()
    checks.add_argument("--check-codex", action="store_true", help="Check OpenAI model")
    checks.add_argument("--check-api", action="store_true", help="Check OpenAI model with a minimal prompt")
    doctor.add_argument("--model", choices=[DEFAULT_CODEX_MODEL])
    demo = sub.add_parser("fetch-demo", help="Download the pinned official Vina tutorial")
    demo.add_argument("--output", type=Path, default=Path("data/demo"))
    for method in ("bindclaw", "claude"):
        replay = sub.add_parser(f"replay-{method}", help=f"Run the {method} small-molecule CPU replay")
        replay.add_argument("task", type=Path)
        replay.add_argument("--output", type=Path, required=True)
        replay.add_argument("--seed", type=int, default=2026)
        replay.add_argument("--search-dockings", type=int, help="Override the search budget including baseline")
    refs = sub.add_parser("prepare-target-references", help="Freeze public records for the fixed target")
    refs.add_argument("task", type=Path)
    refs.add_argument("--output", type=Path, required=True)
    refs.add_argument("--reference-fasta", type=Path, help="Local homolog reference FASTA for MMseqs2")
    refs.add_argument("--bindingdb", action="store_true", help="Include public BindingDB measurements")
    binding = sub.add_parser("prepare-bindingdb", help="Cache BindingDB records for the protein pair")
    binding.add_argument("--data-root", type=Path, default=DATA_ROOT)
    dockq = sub.add_parser("assess-dockq", help="Measure saved small-molecule pose agreement with DockQ")
    dockq.add_argument("run", type=Path)
    dockq.add_argument("--chain", required=True, help="Prepared receptor chain")
    dockq.add_argument("--output", type=Path, required=True)
    dockq.add_argument("--executable", default="DockQ")
    dockq.add_argument("--reassessment", type=Path, help="Also compare independent cofold structures to Vina")
    dockq.add_argument("--model-chain", help="Receptor chain ID in independent predictions")
    dockq.add_argument("--timeout", type=int, default=120)
    verify = sub.add_parser("reassess", help="Independently cofold the initial and submitted ligands")
    verify.add_argument("run", type=Path)
    verify.add_argument("--backend", choices=tuple(EXECUTABLES), required=True)
    verify.add_argument("--references", type=Path, help="Frozen reference snapshot for older runs")
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--construct-fasta", type=Path, help="Target construct sequences keyed by receptor chain")
    verify.add_argument("--cache", type=Path, help="Model data cache (defaults to project RAID)")
    verify.add_argument("--executable", help="Predictor CLI or ESMFold2 Python interpreter")
    verify.add_argument("--timeout", type=int, default=3600, help="Seconds per candidate")
    verify.add_argument("--prepare-only", action="store_true", help="Write predictor inputs and commands")
    fetch_bench = sub.add_parser("fetch-benchmark", help="Download pinned public benchmark inputs")
    fetch_bench.add_argument("name", choices=["dockstring", "molgenbench"])
    fetch_bench.add_argument("--data-root", type=Path, default=DATA_ROOT)
    fetch_bench.add_argument("--workers", type=int, default=8)
    fetch_bench.add_argument("--scope", choices=["inputs", "full"], default="inputs",
                             help="full downloads and extracts every pinned release file")
    prepare_bench = sub.add_parser("prepare-benchmark", help="Adapt benchmark inputs to ligopt tasks")
    prepare_bench.add_argument("name", choices=["dockstring", "molgenbench"])
    selection = prepare_bench.add_mutually_exclusive_group(required=True)
    selection.add_argument("--targets", nargs="+")
    selection.add_argument("--all-targets", action="store_true")
    prepare_bench.add_argument("--per-target", type=int, default=2)
    prepare_bench.add_argument("--workers", type=int, default=1,
                               help="Concurrent MolGenBench target preparation (1-16)")
    prepare_bench.add_argument("--data-root", type=Path, default=DATA_ROOT)
    prepare_bench.add_argument("--profile", choices=["smoke", "standard", "agent"], default="smoke")
    prepare_bench.add_argument("--references-dir", type=Path)
    prepare_bench.add_argument("--source-split", choices=["train", "test"], default="train")
    prepare_bench.add_argument("--output", type=Path)
    prepare_bench.add_argument("--input-root", type=Path, help="Explicit MolGenBench input tree")
    inspections = []
    for name in ("validate-task", "inspect"):
        child = sub.add_parser(name)
        child.add_argument("task", type=Path)
        child.add_argument("--check-codex", action="store_true",
                           help="Check OpenAI model with a minimal prompt")
        inspections.append(child)
    create = sub.add_parser(
        "make-task", help="Make a task from a prepared receptor and reference SDF"
    )
    create.add_argument("--target", required=True)
    create.add_argument("--task-id", required=True)
    create.add_argument("--uniprot")
    create.add_argument("--pdb-id")
    create.add_argument("--assay-target-id")
    create.add_argument("--receptor", type=Path, required=True)
    create.add_argument("--reference-sdf", type=Path, required=True)
    create.add_argument("--center", nargs=3, type=float, required=True)
    create.add_argument("--size", nargs=3, type=float, default=[20, 20, 20])
    create.add_argument("--output", type=Path, required=True)
    prep = sub.add_parser(
        "prepare-receptor", help="Parameterize a curated hydrogenated PDB with Meeko"
    )
    prep.add_argument("pdb", type=Path)
    prep.add_argument("--output-prefix", type=Path, required=True)
    redock = sub.add_parser(
        "redock", help="Dock the initial ligand; compare pose to reference when supplied"
    )
    redock.add_argument("task", type=Path)
    redock.add_argument("--output", type=Path, required=True)
    redock.add_argument("--seed", type=int, default=2026)
    run = sub.add_parser("run")
    run.add_argument("task", type=Path)
    run.add_argument("--method", choices=METHODS, default="codex")
    run.add_argument("--edit-policy", type=Path,
                     help="Verified RSI release directory or explicit JSON. Local ranking for rsi, optional advice for codex.")
    run.add_argument("--review", action="store_true", help="Redock after submission with a new seed")
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--model", choices=[DEFAULT_CODEX_MODEL])
    run.add_argument("--output", type=Path, required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument("tasks", type=Path, nargs="+")
    bench.add_argument("--methods", choices=METHODS, nargs="+", default=["fixed", "greedy"])
    bench.add_argument("--seeds", type=int, nargs="+", default=[2026])
    bench.add_argument("--model", choices=[DEFAULT_CODEX_MODEL])
    bench.add_argument("--output", type=Path, required=True)
    for child in (run, bench):
        child.add_argument("--failure-memory", type=Path, help="Frozen procedural failure memory")
        child.add_argument("--no-failure-credit", action="store_true", help="Baseline harness ablation")
    for child in (run, bench, *inspections):
        child.add_argument("--profile", choices=["agent"], help="Use the multi-round agent budgets")
        child.add_argument("--evidence-mode", choices=["optional", "required", "off"])
        refs_group = child.add_mutually_exclusive_group()
        refs_group.add_argument("--references-dir", type=Path, help="Match snapshots by receptor hash and IDs")
        if child is not bench:
            refs_group.add_argument("--references", type=Path, help="Use a frozen target reference snapshot")
        assay_group = child.add_mutually_exclusive_group()
        assay_group.add_argument("--assays", type=Path, help="Curated split CSV for train-only retrieval")
        assay_group.add_argument("--no-assays", action="store_true", help="Hide assay evidence for ablation")
    fetch = sub.add_parser("fetch-chembl", help="Download raw binding assays by UniProt identity")
    fetch.add_argument("--uniprot", required=True)
    fetch.add_argument("--endpoint", choices=["IC50", "Ki", "Kd"], default="IC50")
    fetch.add_argument("--limit", type=int, default=200)
    fetch.add_argument("--output", type=Path, required=True)
    curate = sub.add_parser("curate-assays")
    curate.add_argument("input", type=Path)
    curate.add_argument("--output", type=Path, required=True)
    split = sub.add_parser("split-assays", help="Assign disjoint scaffold or target groups")
    split.add_argument("input", type=Path)
    split.add_argument("--mode", choices=["scaffold", "target"], default="scaffold")
    split.add_argument("--seed", type=int, default=2026)
    split.add_argument("--output", type=Path, required=True)
    score = sub.add_parser(
        "score-library", help="Score measured ligands without exposing labels to the agent"
    )
    score.add_argument("task", type=Path)
    score.add_argument("assays", type=Path)
    score.add_argument(
        "--target-id", required=True, help="Exact target_id to match in the assay CSV"
    )
    score.add_argument(
        "--split", choices=["train", "validation", "test", "unassigned"], default="test"
    )
    score.add_argument("--limit", type=int, default=20)
    score.add_argument("--seed", type=int, default=2026)
    score.add_argument("--output", type=Path, required=True)
    ranking = sub.add_parser("evaluate-ranking")
    ranking.add_argument("--assays", type=Path, required=True)
    ranking.add_argument("--scores", type=Path, required=True)
    ranking.add_argument(
        "--split", choices=["train", "validation", "test", "unassigned"], default="test"
    )
    ranking.add_argument("--output", type=Path, required=True)
    return root


def configured_tasks(args, paths):
    index = (reference_index(args.references_dir)
             if args.references_dir and args.evidence_mode != "off" else {})
    tasks = []
    for path in paths:
        task = load_task(path)
        if args.profile:
            task_profile(task, args.profile)
        if args.evidence_mode:
            task.codex.evidence_mode = args.evidence_mode
        if getattr(args, "references", None):
            task.target.references = args.references.resolve()
        elif index and task.codex.evidence_mode != "off":
            bind_reference(task, index)
        if args.assays:
            task.target.assays = args.assays.resolve()
        if args.no_assays:
            task.target.assays = None
        if getattr(args, "no_failure_credit", False):
            task.codex.failure_credit = False
        if getattr(args, "failure_memory", None):
            task.codex.failure_memory = args.failure_memory.resolve()
        tasks.append(task)
    return tasks


def execute(args) -> dict:
    command = args.command
    if command == "agent":
        from .experiment_agent import run_agent

        root = args.data_root.resolve()
        options = dict(model=args.model,rounds=args.rounds,budget=args.calls,memory_root=args.memory_root,
                       fresh_budget=args.fresh_budget)
        if args.task == "crbn_yy1" or Path(args.task).resolve() == (
            root / "datasets/crbn_yy1/prepared/task.yaml"
        ).resolve():
            from .glue_run import verified_inputs
            from .ternary_tools import prepared_task

            return prepared_task(root,args.output,verified_inputs(root/"datasets/crbn_yy1"),
                                 goal=args.goal,**options)
        task = load_task(Path(args.task))
        return run_agent(root,task,args.goal or f"Optimize the ligand for {task.target.name}. "
                         "Compare evaluated designs with the reference. Lower docking scores are preferred.",
                         args.output,research=bool(args.goal),**options)
    if command == "experiment-plan":
        return experimental.prepare(args.run, args.output, args.assay_id, args.endpoint,
                                    args.pairs, args.min_fold, simulated=args.simulated)
    if command == "experiment-review":
        return experimental.review(args.directory, args.results, args.source, args.output)
    if command == "paper":
        return lookup_citation(args.provider, args.pmid)
    if command == "prepare-glue":
        from .glue_inputs import prepare

        return prepare(args.data_root.resolve())
    if command == "glue":
        from .glue_run import plan_review, run_glue

        if args.plan_only:
            if not args.panel or args.output:
                raise ValueError("--plan-only needs --panel and does not create an --output")
            return plan_review(args.data_root, args.panel)

        return run_glue(args.data_root, args.output, model=args.model, panel=args.panel,
                        rounds=args.rounds, budget=args.calls, fresh_budget=args.fresh_budget)
    if command == "design":
        from .design import design_command

        return design_command(args)
    if command == "studio":
        from .studio import serve

        return serve(args.web_root, args.data_root, args.port)
    if command == "review-project":
        from .project import review_project

        return review_project(args.brief, args.output, args.run, args.assays, args.library)
    if command == "export-bundle":
        from .molecular_report import export_bundle

        return export_bundle(args.run, args.output, args.assays)
    if command == "export-report":
        from .report import export_report

        return export_report(args.run, args.output, args.assays)
    if command in ("replay-bindclaw", "replay-claude"):
        from .workflow_replay import replay

        return replay(load_task(args.task), args.output, command.removeprefix("replay-"),
                      args.seed, args.search_dockings)
    if command == "assess-dockq":
        return assess_dockq(args.run, args.output, args.chain, args.executable, args.timeout,
                            args.reassessment, args.model_chain)
    if command == "reassess":
        return reassess(args.run, args.output, args.backend, args.references, args.executable,
                        args.prepare_only, args.timeout, args.cache, args.construct_fasta)
    if command == "prepare-bindingdb":
        from .bindingdb import prepare
        from .pair_references import CATALOG

        specs = json.loads(CATALOG.read_text())
        return prepare(args.data_root.resolve(), [row["accession"] for row in specs.values()])
    if command == "prepare-target-references":
        return prepare_references(load_task(args.task), args.output, args.reference_fasta,
                                  include_bindingdb=args.bindingdb)
    if command == "fetch-benchmark":
        return fetch_benchmark(args.name, args.data_root, args.workers, args.scope)
    if command == "prepare-benchmark":
        targets = (available_benchmark_targets(args.name, args.data_root, args.input_root)
                   if args.all_targets else args.targets)
        return prepare_benchmark(args.name, targets, args.per_target, args.data_root,
                                 args.profile, args.source_split, args.output, args.input_root,
                                 args.workers, args.references_dir)
    if command == "doctor":
        result = {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "packages": versions(),
            "reference_and_pose_tools": {n: shutil.which(n) for n in ("mmseqs", "DockQ")},
            "cofold_predictors": {b: predictor_runtime(b) for b in EXECUTABLES},
            "codex_model": args.model or DEFAULT_CODEX_MODEL,
        }
        if args.check_codex or args.check_api:
            result["openai"] = check_local_codex(args.model or DEFAULT_CODEX_MODEL)
            result["api_model_access"] = "ok"
        return result
    if command == "fetch-demo":
        return {"task": str(fetch_demo(args.output))}
    if command == "fetch-chembl":
        return fetch_chembl(args.uniprot, args.endpoint, args.limit, args.output)
    if command == "curate-assays":
        return curate_assays(args.input, args.output)
    if command == "split-assays":
        return split_assays(args.input, args.output, args.mode, args.seed)
    if command == "evaluate-ranking":
        return evaluate_ranking(args.assays, args.scores, args.output, args.split)
    if command == "make-task":
        return make_task(
            args.target,
            args.receptor,
            args.reference_sdf,
            args.center,
            args.size,
            args.output,
            args.task_id,
            args.uniprot,
            args.pdb_id,
            args.assay_target_id,
        ).model_dump(mode="json")
    if command == "prepare-receptor":
        executable = shutil.which("mk_prepare_receptor.py")
        if executable is None:
            raise RuntimeError("Meeko receptor preparation command is not installed")
        if not args.pdb.is_file():
            raise ValueError("Input PDB is missing")
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        if list(args.output_prefix.parent.glob(args.output_prefix.name + "*.pdbqt")):
            raise ValueError("Prepared receptor output already exists")
        log = args.output_prefix.with_suffix(".preparation.log")
        with log.open("w") as stream:
            result = subprocess.run(
                [executable, "--read_pdb", str(args.pdb), "-o", str(args.output_prefix), "-p"],
                stdout=stream,
                stderr=stream,
                timeout=180,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"Receptor preparation failed; inspect {log}")
        return {"output_prefix": str(args.output_prefix), "log": str(log)}
    if command == "benchmark":
        tasks = configured_tasks(args, args.tasks)
        for task in tasks:
            Evidence(task)  # Preflight the full cohort before starting any model or docking.
        return benchmark(
            tasks,
            list(dict.fromkeys(args.methods)),
            list(dict.fromkeys(args.seeds)),
            args.output,
            args.model,
        )
    if command in {"validate-task", "inspect", "run"}:
        task, = configured_tasks(args, [args.task])
    else:
        task = load_task(args.task)
    if command in {"validate-task", "inspect"}:
        evidence = Evidence(task)
        result = {
            "target_reference_sources": {k: v["status"] for k, v in evidence.references.get("sources", {}).items()},
            "valid": True, "task_id": task.task_id, "evidence": evidence.context(),
            "enabled_tools": enabled_tools(task.codex.failure_credit, evidence.references,
                                           bool(evidence.assays)),
            "budget": task.budget.model_dump(), "max_tool_calls": task.codex.max_tool_calls,
            "initial_assessment": assess(
                task.initial_ligand.smiles, task.initial_ligand.smiles, task.constraints
            ),
        }
        if command == "inspect":
            result.update(target=pocket_context(task), atom_table=atom_table(task.initial_ligand.smiles))
        if args.check_codex:
            result["codex"] = check_local_codex()
        return result
    if command == "redock":
        return dock(task.initial_ligand.smiles, task, args.output.resolve(), args.seed)
    if command == "run":
        return run_task(task, args.output, args.method, args.seed, args.model, review=args.review,
                        edit_policy=args.edit_policy)
    if command == "score-library":
        if task.target.assay_target_id != args.target_id:
            raise ValueError(
                "Task assay_target_id must match --target-id; verify receptor/assay identity first"
            )
        if not 1 <= args.limit <= 10000:
            raise ValueError("Library limit must be between 1 and 10000")
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Library output directory must be empty")
        selected = [
            r
            for r in read_csv(args.assays)
            if r["target_id"] == args.target_id and r["split"] == args.split
        ][: args.limit]
        if not selected:
            raise ValueError("No assay rows match target_id and split")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output / "protocol.json",
            {
                "task": task.model_dump(mode="json"),
                "source_sha256": source_sha256(),
                "assay_target_id": args.target_id,
                "target_mapping": "User asserts this assay target matches the supplied receptor",
                "split": args.split,
                "seed": args.seed,
            },
        )
        rows = []
        for index, ligand in enumerate(selected):
            result = dock(
                ligand["smiles"], task, args.output.resolve() / f"ligand_{index:04d}", args.seed
            )
            rows.append(
                {
                    **{
                        key: ligand[key]
                        for key in ("target_id", "assay_id", "compound_id", "endpoint")
                    },
                    "docking_score": result.get("score", ""),
                    "status": result["status"],
                    "error": result.get("error", ""),
                }
            )
            write_csv(
                args.output / "scores.csv",
                rows,
                [
                    "target_id",
                    "assay_id",
                    "compound_id",
                    "endpoint",
                    "docking_score",
                    "status",
                    "error",
                ],
            )
        return {
            "scored": len(rows),
            "successful": sum(r["status"] == "ok" for r in rows),
            "scores": str(args.output / "scores.csv"),
        }
    raise ValueError(f"Unsupported command: {command}")


def main() -> int:
    args = parser().parse_args()
    try:
        result = execute(args)
    except Exception as exc:
        print(redact(f"{type(exc).__name__}: {exc}"), file=sys.stderr)
        return 1
    print(redact(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False)))
    if result.get("status") == "failed":
        return 1
    if "runs" in result and any(r["status"] != "completed" for r in result["runs"]):
        return 1
    return 0
