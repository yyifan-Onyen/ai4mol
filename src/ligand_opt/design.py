"""Single-input, local small-molecule design. No model credentials or paid calls."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml
from rdkit.Chem.Scaffolds import MurckoScaffold

from . import funnel
from .benchmark_download import DATA_ROOT
from .chemistry import assess, canonical
from .design_audit import trajectory_index
from .design_tools import bind_design_evidence, review_locked_selection, tool_coverage
from .docking import dock, pocket_context
from .models import Budget, Constraints, DockingConfig, Ligand, Target, Task, load_task
from .replicates import plan, verify_pairs
from .report import build_report
from .session import MolecularSession
from .target_input import MAX_BYTES, prepared, structure, validate_id
from .utils import sha256, utc_now, write_json
from .workflow_replay import carbon_sites

# Small, fixed exploratory panel. No measurements or benchmark scores are used.
STARTERS = ("NC(=O)c1ccccc1", "Oc1ccc(-c2ccncc2)cc1", "COc1ccc(C(N)=O)cc1", "Nc1ncc2ccccc2n1")


def screen(target: Target, output: Path, seed: int) -> tuple[Task, list]:
    scores, tasks = [], []
    for i, entry in enumerate(STARTERS):
        smiles = canonical(entry)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
        task = Task(
            task_id="design_" + sha256(target.receptor_pdbqt)[:12],
            target=target,
            initial_ligand=Ligand(smiles=smiles),
            constraints=Constraints(scaffold_smiles=scaffold),
            docking=DockingConfig(exhaustiveness=2),
            provenance="Exploratory single-chain model and screened starter panel v1",
        )
        if not assess(smiles, smiles, task.constraints)["feasible"]:
            raise ValueError("Invalid starter library")
        result = dock(smiles, task, output / "screen" / f"s{i}", seed)
        scores.append(dict(smiles=smiles, status=result["status"], score=result.get("score")))
        if result["status"] == "ok":
            tasks.append((result["score"], i, task))
    write_json(output / "screen.json", scores)
    if not tasks:
        raise ValueError("No starting molecule could be docked")
    return min(tasks)[2], scores


@dataclass(frozen=True)
class Followup:
    """Validated prior decision. Only the local server can supply a prepared task."""

    task: Task
    parent_run: str
    parent_candidate: str
    report_sha256: str
    simulated: bool
    seed: int


def prepare(
    identifier,
    data,
    root,
    output,
    seed,
    progress,
    search_dockings,
    strategy,
    *,
    references=None,
    assays=None,
    no_evidence=False,
    followup=None,
):
    progress("resolve")
    match = prepared(identifier, root) if identifier else None
    if followup is not None:
        task = followup.task.model_copy(deep=True)
        progress("structure")
        progress("site")
        info = dict(
            name=task.target.name[:80],
            source="Paired feedback",
            site="inherited",
            seed_source="feedback",
            chain=None,
            feedback=dict(
                run=followup.parent_run,
                candidate=followup.parent_candidate,
                report_sha256=followup.report_sha256,
                simulated=followup.simulated,
            ),
        )
        identifier = task.target.uniprot_id or task.target.pdb_id
        scores = []
    elif match:
        task, info = match
        progress("structure")
        progress("site")
        scores = []
    else:
        receptor, pocket, info = structure(identifier, data, root, output, progress)
        target = Target(
            name=info["name"],
            receptor_pdbqt=receptor,
            pocket=pocket,
            uniprot_id=info["uniprot"],
            pdb_id=info["pdb"],
        )
        progress("screen")
        task, scores = screen(target, output, seed)
    if no_evidence:
        task.codex.evidence_mode = "off"
    bind_design_evidence(
        task, root, output, prepared=match is not None, references=references, assays=assays
    )
    task.budget = (
        Budget(
            max_steps=6 if strategy == "iterative" else funnel.CAP // funnel.BATCH,
            max_docking_evaluations=search_dockings,
            candidates_per_step=funnel.BATCH,
            max_proposals=funnel.CAP,
        )
        if strategy in {"funnel", "iterative"}
        else Budget(
            max_steps=search_dockings * 3,
            max_docking_evaluations=search_dockings,
            candidates_per_step=1,
            max_proposals=search_dockings * 3,
        )
    )
    task.codex.max_tool_calls = max(48, task.budget.max_steps * 3 + 16)
    task.docking.exhaustiveness = 2
    task_path = output / "task.yaml"
    task_path.write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
    task = load_task(task_path)
    if not pocket_context(task)["residues_in_box"]:
        raise ValueError("The proposed box does not contain receptor atoms")
    info.update(
        identifier=identifier,
        seed=seed,
        task_sha256=sha256(task_path),
        receptor_sha256=sha256(task.target.receptor_pdbqt),
        pocket=task.target.pocket.model_dump(mode="json"),
        screen=scores,
    )
    write_json(output / "source.json", info)
    return task, info


def _search(session):
    """Use the same logged domain tools as interactive sessions, under a fixed CPU policy."""
    session.tool("get_task_state", {})
    attempted = set()
    while not session.budget_reason() and session.steps < session.task.budget.max_steps:
        parent = session.tool("inspect_ligand", {"candidate_id": "best"})
        sites = sorted(
            carbon_sites(parent),
            key=lambda x: (abs(x["nearest_distance_angstrom"] - 4.5), x["ligand_atom_index"]),
        )
        choices = (
            (site["ligand_atom_index"], fragment) for fragment in ("[*]F", "[*]O") for site in sites
        )
        pick = next((x for x in choices if (parent["candidate_id"], *x) not in attempted), None)
        if pick is None:
            break
        attempted.add((parent["candidate_id"], *pick))
        batch = session.tool(
            "edit_ligand",
            dict(
                parent_id=parent["candidate_id"],
                edits=[
                    dict(
                        operation="attach",
                        atom_index=pick[0],
                        fragment_smiles=pick[1],
                        rationale="Next unused site on the best feasible parent by observed contact clearance.",
                    )
                ],
            ),
        )
        candidate = batch["candidates"][0]
        if candidate["status"] == "pending":
            session.tool("evaluate_candidate", {"candidate_id": candidate["candidate_id"]})
    return session.best["candidate_id"]


def _candidates(session):
    rows = []
    for record in session.records:
        if record["status"] == "ok" and record["feasible"]:
            rows.append(
                dict(
                    id=record["candidate_id"],
                    smiles=record["smiles"],
                    score=record["score"],
                    properties=record["properties"],
                    similarity=record["similarity"],
                    parent=record.get("parent_id"),
                    sdf=Path(record["pose_sdf"]).read_text(),
                )
            )
    return sorted(rows, key=lambda r: (r["score"], r["id"]))


def run_design(
    target: str | bytes | Followup,
    output: Path,
    *,
    root: Path = DATA_ROOT,
    seed: int = 2026,
    search_dockings: int | None = None,
    strategy: str = "funnel",
    progress=lambda stage: None,
    references: Path | None = None,
    assays: Path | None = None,
    no_evidence: bool = False,
    edit_policy: Path | None = None,
    dock_fn=None,
) -> dict:
    if strategy not in {"funnel", "guided", "iterative"}:
        raise ValueError("Unknown single-input search strategy")
    pool_policy = None
    if edit_policy is not None:
        from .edit_policy import load_policy

        if strategy != "iterative":
            raise ValueError("Design with --edit-policy requires --strategy iterative")
        pool_policy = load_policy(edit_policy)
    if search_dockings is None:
        search_dockings = 17 if strategy in {"funnel", "iterative"} else 5
    followup = target if isinstance(target, Followup) else None
    if followup:
        seed = followup.seed
    if not 0 <= seed <= 2147483642:
        raise ValueError("Use a non-negative seed with room for three distinct repeat seeds")
    if not 2 <= search_dockings <= 20:
        raise ValueError("Use between 2 and 20 search dockings including the baseline")
    identifier = validate_id(target) if isinstance(target, str) else None
    data = None if identifier else target
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Design output must be empty")

    def advance(stage):
        with (output / "stages.jsonl").open("a") as log:
            log.write(json.dumps({"stage": stage, "time": utc_now()}) + "\n")
        progress(stage)

    task, info = prepare(
        identifier,
        data,
        root.resolve(),
        output,
        seed,
        advance,
        search_dockings,
        strategy,
        references=references,
        assays=assays,
        no_evidence=no_evidence,
        followup=followup,
    )
    advance("search")
    run = output / "run"
    frozen = plan(seed, task.docking.exhaustiveness)
    session = MolecularSession(
        task,
        run,
        strategy,
        seed,
        dock_fn or dock,
        pocket_context,
        review_plan=frozen,
        pool_policy=pool_policy,
    )
    session.decision("freeze_review", **frozen, source_sha256=sha256(output / "source.json"))
    try:
        session.initialize()
        if strategy in {"funnel", "iterative"}:
            chosen = funnel.search(session, advance)
        else:
            chosen = _search(session)
        diagnostics = review_locked_selection(session, chosen)
        session.tool("check_candidate_assay", {"candidate_id": chosen})
        session.tool("submit_candidate", {"candidate_id": chosen})
    except Exception as exc:
        session.finish("failed", "execution_error", exc)
        raise
    session.finish("completed", "submitted")
    advance("review")
    review_count = verify_pairs(run, frozen, dock_fn=dock_fn)
    advance("report")
    report = build_report(run)
    write_json(output / "report.json", report)
    write_json(output / "trajectory_index.json", trajectory_index(output))
    candidates = _candidates(session)
    backbone = "\n".join(
        line[:54]
        for line in task.target.receptor_pdbqt.read_text().splitlines()
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA"
    )
    result = {
        "format": "ligopt-design-1",
        "tool_coverage": tool_coverage(session, report),
        "selection_review": diagnostics,
        "report": report,
        "candidates": candidates,
        "backbone": backbone,
        "source": {k: v for k, v in info.items() if k not in {"skipped"}},
        "review_dockings": review_count,
        "proposals": session.proposals,
        "total_dockings": len(info["screen"])
        + session.calls
        + review_count
        + (session.funnel["selection_dockings"] if session.funnel else 0),
    }
    write_json(output / "design.json", result)
    advance("completed")
    return result


def design_command(args):
    target = args.target
    if Path(target).suffix.lower() in {".pdb", ".ent"}:
        if Path(target).stat().st_size > MAX_BYTES:
            raise ValueError("Expected a PDB file up to 10 MB")
        target = Path(target).read_bytes()
    output = args.output
    if not output:
        folder = args.data_root / "runs"
        folder.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="design_", dir=folder))
    result = run_design(
        target,
        output,
        root=args.data_root,
        seed=args.seed,
        search_dockings=args.search_dockings,
        strategy=args.strategy,
        edit_policy=args.edit_policy,
        references=args.references,
        assays=args.assays,
        no_evidence=args.no_evidence,
    )
    return dict(
        output=str(output.resolve()),
        tool_coverage=result["tool_coverage"],
        selection_review=result["selection_review"],
        report=result["report"],
        source=result["source"],
        total_dockings=result["total_dockings"],
        candidates=[{k: v for k, v in c.items() if k != "sdf"} for c in result["candidates"]],
    )
