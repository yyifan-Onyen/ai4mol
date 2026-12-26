"""Structure and chemistry tools for the prepared protein pair. No driver or ranking."""

from __future__ import annotations

import json
import shutil

import gemmi
from rdkit import Chem
from scipy.spatial import cKDTree

from . import glue_openfold, glue_predict
from .glue_geometry import (
    GROUPS,
    atom_names,
    geometry_metrics,
    points,
    pose_metrics,
    prescreen,
    read_pose,
    xyz,
)
from .glue_inputs import sequence
from .glue_local import local_check
from .utils import sha256, write_json

DESCRIPTIONS = {
    "boltz2": "Predict three complex structures. ID:seed uses prepared hints, ID:blind omits hints. apo means no ligand.",
    "openfold3": "Predict five complex structures without hints. apo means no ligand.",
    "interface_scan": "Estimate distances and clashes for a subset of edits on existing scaffold poses. No new folding.",
    "local_relax": "Optimize an existing predicted ensemble locally with fixed proteins and check contacts.",
}


def edit_space(task):
    """Offer every feasible scaffold attachment in the common chemical space, unranked."""
    from .experiment_tools import chemical_menu

    names = {v: k for k, v in GROUPS.items()}
    names.update({"[*]O": "OH", "[*]C(=O)N": "CONH2"})
    return {
        f"{names.get(e.fragment_smiles, e.fragment_smiles)}@{e.atom_index + 1}": e
        for e in chemical_menu(task).values()
        if e.operation == "attach"
    }


class TernaryTools:
    """Optional evaluator plugin. It never chooses tools, submissions or the next round."""

    descriptions = DESCRIPTIONS
    evaluators = {"boltz2", "openfold3"}
    control_ids = {"apo"}

    def diagnostics(self, tools, offered):
        checks = [r for r in tools.evidence() if r["method"] in self.evaluators]
        for r in checks:
            if r["candidate_id"] == "apo" and r["protein_contacts"]:
                yield dict(
                    category="case",
                    reason="background_without_ligand",
                    method=r["method"],
                    contacts=r["protein_contacts"],
                    total=r["total"],
                )
        comparisons = sorted({(r["method"], r["condition"]) for r in checks if not r["control"]})
        for method, condition in comparisons:
            absent = [
                cid
                for cid in ("apo", "c0000")
                if not any(
                    r["candidate_id"] == cid
                    and r["method"] == method
                    and r["condition"] == condition
                    for r in checks
                )
            ]
            if absent:
                yield dict(
                    category="agent_choice"
                    if method in offered
                    and not any(
                        f["tool"] == method and f["choice"].split(":")[0] in absent
                        for f in tools.failures
                    )
                    else "workflow",
                    reason="missing_comparison",
                    controls=absent,
                    method=method,
                    condition=condition,
                )
        if not comparisons and not any(
            f["tool"] in self.evaluators and f["choice"].split(":")[0] not in tools.control_ids
            for f in tools.failures
        ):
            yield dict(
                category="agent_choice"
                if offered & self.evaluators and "edit_ligand" in offered
                else "workflow",
                reason="no_pair_measurement",
                available=sorted(offered & self.evaluators),
            )

    baseline_name = "LWK"
    goal = """CRBN and YY1 are two known human proteins. We want to identify a small molecule X that can interact with both proteins and facilitate the formation of a stable three-dimensional ternary complex (CRBN–X–YY1).

Investigate the two proteins, propose potential small-molecule candidates, and evaluate their ability to stabilize the ternary complex using the available tools. Provide supporting evidence for your final recommendation.

LWK is provided as a starting scaffold for molecular optimization."""

    def __init__(self, root, info, fresh_budget):
        self.root = root
        self.data = root / "datasets/crbn_yy1"
        self.info = info
        self.fresh = fresh_budget
        self.poses = {}
        self.contact_records = {}

    def bind(self, tools):
        self.menu = tools.menu
        self.candidates = tools.candidates

    def resume(self, prior):
        # The new plugin's prediction allowance is per round. These are existing files.
        self.poses = prior.poses
        self.contact_records = prior.contact_records

    def measurement_history(self, snapshot):
        from .glue_feedback import measurement_history

        return measurement_history(self.root / "runs", snapshot)

    def available(self):
        all_ids = [*self.candidates, "apo"]
        return dict(
            boltz2=[f"{cid}:{seed}" for cid in all_ids for seed in ("17", "101", "307", "blind")],
            openfold3=all_ids,
            interface_scan=[k for k in self.poses if k.startswith("c0000:")],
            local_relax=[k for k in self.poses if not k.startswith("c0000:")],
        )

    def eligible(self, row):
        return bool(row.get("site") and row.get("structure"))

    def measure(self, s, folder, name, choice):
        cid, _, setting = choice.partition(":")
        row = self.candidates.get(cid, dict(name="apo", smiles=None, site=None, candidate_id="apo"))
        smi, site = row["smiles"], row["site"]
        base = dict(
            design=row["name"],
            candidate_id=cid,
            control=not bool(site),
            method=name,
            condition=setting or "default",
        )
        if name == "interface_scan":
            paths = self.poses[choice]
            scan = prescreen(s.task, [read_pose(f, self.info, smi) for f in paths])
            write_json(folder / "scan.json", scan)
            return dict(
                columns=["edit", "median_distance_A", "steric_passes_of_3"],
                rows=[
                    [r["name"], r["median_distance_A"], r["hits"]]
                    for r in scan
                    if r["name"] in self.menu
                ],
            )
        if name == "local_relax":
            paths = self.poses[choice]
            model = dict(
                **row,
                paths={setting: str(paths[0].parent)},
                samples={setting: [dict(model=f.name) for f in paths]},
            )
            rows = local_check(self.data, self.info, s.task, [model], folder)[cid]
            hits = sum(r["retained"] for r in rows)
            return dict(
                **base,
                hits=hits,
                total=len(rows),
                problems=["lost_contact_or_geometry"] if hits < len(rows) else [],
            )
        if name == "boltz2":
            blind = setting == "blind"
            seed = 613 if blind else int(setting)
            sub = (
                "blind"
                if blind
                else "holdout"
                if seed == 307
                else "no_ligand"
                if not smi
                else "predictions"
            )
            params = (
                self.data,
                smi,
                seed,
                self.root / "datasets/boltz/prepared",
                self.data / "prepared" / sub,
            )
            directory = glue_predict.cached_prediction(*params, blind=blind)
            cached = directory is not None
            if not cached:
                self.charge()
                directory = glue_predict.predict(*params, blind=blind)
            paths = sorted(directory.glob("complex_model_*.cif"))
            naming = atom_names
            expected = glue_predict.SAMPLES
            write_json(
                folder / "request.json",
                json.loads((directory.parents[2] / "request.json").read_text()),
            )
        else:
            assert name == "openfold3"
            rows = [row] if smi else []
            cached = glue_openfold.cached_predictions(self.root, self.info, rows)[cid]
            if not cached:
                self.charge()
            directory = glue_openfold.predictions(
                self.root, self.info, rows, folder, include_apo=not smi, read_only=cached
            )[cid]
            paths = sorted(directory.glob("*_model.cif"))
            naming = glue_openfold.atom_labels
            expected = glue_openfold.SAMPLES
        if len(paths) != expected:
            raise ValueError("Incomplete ensemble")
        samples = []
        for f in paths:
            model = gemmi.read_structure(str(f))[0]
            if any(sequence(model[k]) != self.info["sequences"][k] for k in "AT"):
                raise ValueError("Wrong protein sequence")
            zf = points([r for r in model["T"] if 325 <= r.seqid.num <= 347])
            d = float(cKDTree(xyz(points(model["A"]))).query(xyz(zf))[0].min())
            stats = {}
            if smi:
                stats = (
                    pose_metrics(f, self.data, self.info, smi, site)
                    if name == "boltz2"
                    else geometry_metrics(f, self.data, self.info, smi, site, naming=naming)
                )
                if stats["geometry_ok"] and "structure" not in row:
                    mol = read_pose(f, self.info, smi, naming=naming)[0]
                    mol.SetProp("_Name", cid + " " + row["name"])
                    with Chem.SDWriter(str(s.output / (cid + ".sdf"))) as writer:
                        writer.write(mol)
                    shutil.copyfile(f, s.output / (cid + ".cif"))
                    row["structure"] = dict(
                        method=name, choice=choice, model=f.name, sha256=sha256(f)
                    )
            elif sorted(c.name for c in model) != ["A", "T"]:
                raise ValueError("Unexpected ligand in control")
            samples.append(dict(**stats, path=str(f), sha256=sha256(f), zf2_A=round(d, 5)))
        write_json(folder / "samples.json", samples)
        if smi:
            self.contact_records.setdefault(cid, []).append(
                dict(
                    method=name,
                    condition=base["condition"],
                    cached=cached,
                    models=[
                        dict(
                            valid=r["geometry_ok"],
                            nearest_YY1_A=r["nearest_YY1_A"],
                            added_group_A=(r["added_closest"] or {}).get("distance_A"),
                            contacted_residues=r["yy1_4A"],
                            nearest_added_contact=r["added_closest"],
                            retained_reference_residues=r["pocket_retained"],
                            failed_checks=r["failed_geometry_checks"],
                        )
                        for r in samples
                    ],
                )
            )
        if name == "boltz2" and smi:
            self.poses[choice] = paths
        result = dict(
            **base,
            total=len(samples),
            cached=cached,
            protein_contacts=sum(r["zf2_A"] <= 4 for r in samples),
        )
        if smi:
            problems = {p for r in samples for p in r["failed_geometry_checks"]}
            bridges = sum(r["geometry_ok"] and bool(r["yy1_4A"]) for r in samples)
            result.update(valid_geometry=sum(r["geometry_ok"] for r in samples), bridges=bridges)
            if site:
                hits = sum(r["geometry_ok"] and r["added_within_A"]["4.0"] for r in samples)
                if any(not r["added_within_A"]["4.0"] for r in samples):
                    problems.add("added_group_misses_YY1")
                result.update(hits=hits, problems=sorted(problems))
        result["interpretation"] = (
            "Computational geometry only. protein_contacts counts YY1 325–347 within 4 Å of CRBN. "
            "Bridges require valid whole-ligand contact. Hits require valid geometry, retained "
            "CRBN pocket and added group within 4 Å of YY1. None measures stability."
        )
        return result

    def charge(self):
        if self.fresh <= 0:
            raise PredictionBudgetExceeded("Fresh prediction budget exhausted")
        self.fresh -= 1


class PredictionBudgetExceeded(RuntimeError):
    """A requested condition is absent from cache and exceeds this episode's resource limit."""


def prepared_task(root, output, info, *, fresh_budget=2, goal=None, **options):
    """Bind the project data to the same task-independent molecular agent."""
    from .experiment_agent import run_agent
    from .models import load_task

    data = root / "datasets/crbn_yy1/prepared"
    task = load_task(data / "task.yaml")
    if (
        task.initial_ligand.smiles != info["smiles"]
        or sha256(task.target.receptor_pdbqt) != info["sha256"]["prepared_A.pdbqt"]
        or sha256(task.initial_ligand.reference_sdf) != info["sha256"]["lwk.sdf"]
    ):
        raise ValueError("Inconsistent molecular inputs")

    from .pair_references import ProteinSources

    sources = ProteinSources(data.parent, dict(info, template_pdb=task.target.pdb_id))

    def pair_geometry_v1():
        return TernaryTools(root, info, fresh_budget)

    return run_agent(
        root,
        task,
        goal or TernaryTools.goal,
        output,
        inputs=data / "inputs.json",
        plugins=[pair_geometry_v1],
        research=True,
        sources=sources,
        baseline=TernaryTools.baseline_name,
        menu=edit_space(task),
        fresh_budget=fresh_budget,
        **options,
    )
