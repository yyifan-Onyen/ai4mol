"""Reconstruct edited molecules and compare them with actual SDF graphs, including stereo.

Reads an extracted research delivery. No model calls, docking, ranking, or rescoring.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from verify_rsi_export import csv_bytes, digest, read, require, sha

from ligand_opt.chemistry import apply_edit, assess, canonical, molecule
from ligand_opt.models import Constraints, Edit

INITIAL = "c0000"


def sdf_graphs(file):
    """Use the atom and bond block as the source of identity, independent of SDF tags."""
    records = {}
    for i, mol in enumerate(Chem.SDMolSupplier(str(file), removeHs=False), 1):
        context = f"{file.name} record {i}"
        require(mol is not None and mol.GetNumConformers() == 1, context)
        coords = mol.GetConformer()
        require(
            coords.Is3D() and all(math.isfinite(v) for p in coords.GetPositions() for v in p),
            context,
        )
        props = mol.GetPropsAsDict(autoConvertStrings=False)
        cid = props.get("id", props.get("candidate_id"))
        label = props.get("SMILES", props.get("smiles"))
        require(cid and cid not in records and label, context)
        graph = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        require(graph == canonical(label), f"SDF graph identity {context}")
        records[cid] = graph
    require(records, "no SDF structures")
    return records


def nano_records(folder):
    """Link each edit action to the pending and evaluated structural records."""

    def lines(key):
        return [json.loads(line) for line in (folder / key).read_bytes().splitlines()]

    pending, done = {}, {}
    for r in lines("trajectory.jsonl"):
        cid = r["candidate_id"]
        require(r["status"] in ("pending", "ok"), "unfinished molecular screen")
        group = pending if r["status"] == "pending" else done
        require(cid not in group and cid not in done, "repeated trajectory entry")
        group[cid] = r
    require(set(pending) == set(done) - {INITIAL}, "proposal coverage")
    edits = []
    for call in lines("tool_calls.jsonl"):
        if call["tool"] != "edit_ligand":
            continue
        args = call["arguments"]
        for edit, item in zip(args["edits"], call["result"]["candidates"], strict=True):
            cid = item["candidate_id"]
            proposal, final = pending.pop(cid), done[cid]
            require(
                proposal["parent_id"] == final["parent_id"] == args["parent_id"]
                and edit == proposal["edit"] == final["edit"] == item["edit"]
                and all(
                    item[k] == proposal[k] == final[k]
                    for k in (
                        "smiles",
                        "parent_smiles",
                        "feasible",
                        "violations",
                        "similarity",
                        "properties",
                    )
                ),
                "tool/trajectory edit binding",
            )
            edits.append(
                dict(
                    cid=cid,
                    arm="nano",
                    wave=final["step"],
                    parent_id=final["parent_id"],
                    smiles=final["smiles"],
                    parent_smiles=final["parent_smiles"],
                    edit=edit,
                )
            )
    require(not pending, "molecular edit absent from tool log")
    return edits, done


def verify_step(role, r, origin, graphs):
    cid, parent = r["cid"], r["parent_id"]
    src = origin[parent]
    edit = Edit.model_validate(r["edit"])
    require(
        r.get("parent_smiles", src) == src
        and cid != INITIAL
        and apply_edit(src, edit) == r["smiles"] == graphs[cid]
        and graphs[cid] != src,
        "chemical edit " + role + "/" + cid,
    )
    return dict(
        scope=role,
        arm=r["arm"],
        wave=r["wave"],
        parent_id=parent,
        candidate_id=cid,
        parent_smiles=src,
        operation=edit.operation,
        atom_index=edit.atom_index,
        fragment_smiles=edit.fragment_smiles,
        smiles=graphs[cid],
    )


def inspect_scope(role, task, sdf, edits, parents, trajectory=None):
    initial = canonical(task["initial_ligand"]["smiles"])
    bounds = Constraints.model_validate(task["constraints"])
    graphs = sdf_graphs(sdf)
    require(
        graphs[INITIAL] == initial and len(set(graphs.values())) == len(graphs),
        "parent or duplicate structure",
    )
    if trajectory is not None:
        require(set(graphs) == set(trajectory), "graph and trajectory coverage")
    prior = parents.copy()
    available = {}
    actions = []
    for r in edits:
        arm, cid, owner, wave = r["arm"], r["cid"], r["parent_id"], r["wave"]
        require(
            owner in prior or (arm, owner) in available and available[arm, owner] < wave,
            "unavailable parent " + owner,
        )
        require((arm, cid) not in available, "repeated structure in one arm")
        actions.append(verify_step(role, r, graphs | prior, graphs))
        available[arm, cid] = wave
    require(
        set(graphs) - {INITIAL} == {r["candidate_id"] for r in actions},
        "unaccounted candidate graph",
    )
    props = []
    for cid, smi in sorted(graphs.items()):
        result = assess(smi, initial, bounds)
        require(
            result["feasible"] and not result["violations"], f"molecular constraints {role}/{cid}"
        )
        if trajectory:
            entry = trajectory[cid]
            require(
                entry["smiles"] == smi and all(entry[k] == v for k, v in result.items()),
                "molecular property changes",
            )
        props.append(
            dict(
                scope=role,
                candidate_id=cid,
                smiles=smi,
                formula=rdMolDescriptors.CalcMolFormula(molecule(smi)),
                similarity=result["similarity"],
                **result["properties"],
                feasible=result["feasible"],
            )
        )
    return graphs, props, actions


def build(root):
    summary, properties, edits = {}, {}, []
    constraints = {}

    def add(role, task, sdf, data, parents, trajectory=None):
        graph, values, operations = inspect_scope(role, task, sdf, data, parents, trajectory)
        edits.extend(operations)
        properties[role] = values
        constraints[role] = task["constraints"]
        summary[role] = dict(
            structures=len(values),
            edits=len(operations),
            by_arm=dict(Counter(e["arm"] for e in operations)),
            sdf_sha256=sha(sdf.read_bytes()),
            constraints_sha256=digest(task["constraints"]),
        )
        return graph

    for role, p, key in [("abl1_nano", "nano/abl1", ""), ("glue_nano", "nano/glue", "panel")]:
        folder = root / p
        task = read(folder / key / "protocol.json")["task"]
        data, trajectory = nano_records(folder / key)
        add(
            role,
            task,
            folder / "candidates.sdf",
            data,
            {INITIAL: canonical(task["initial_ligand"]["smiles"])},
            trajectory,
        )

    abl = root / "abl1"
    refine = abl / "refine"
    proto = read(refine / "protocol.json")
    with (abl / "pool/pool.csv").open(encoding="utf-8", newline="") as f:
        pool = {r["id"]: r["smiles"] for r in csv.DictReader(f)}
    parents = {k: v["smiles"] for k, v in proto["parents"].items()}
    require(all(pool[k] == v for k, v in parents.items()), "changed pool parent")
    initial = []
    for wave in range(1, 4):
        raw = read(refine / f"wave{wave}-proposals.json")
        scored = read(refine / f"wave{wave}.json")["proposals"]
        for arm in proto["arms"]:
            for a, b in zip(raw[arm], scored[arm], strict=True):
                require(
                    a["wave"] == wave and all(a[k] == b[k] for k in a), "changed edit after docking"
                )
                initial.append(dict(a, arm=arm))
    prior = add("abl1_refine", proto["task"], refine / "new_children.sdf", initial, parents)
    family = abl / "lineages"
    with zipfile.ZipFile(family / "traces.zip") as archive:
        task = json.loads(archive.read("protocol.json"))["task"]
    rows = read(family / "analysis.json")["rows"]
    graphs = add("abl1_lineages", task, family / "children.sdf", rows, prior)
    require(
        constraints["abl1_nano"] == constraints["abl1_refine"] == constraints["abl1_lineages"],
        "ABL1 comparison constraints",
    )
    locked = read(abl / "stability/analysis.json")["candidates"]
    for cid, r in locked.items():
        require(
            sdf_graphs(abl / "stability" / (cid + ".sdf")) == {cid: graphs[cid]}
            and r["smiles"] == graphs[cid],
            "changed submitted SDF",
        )
    data = [v for rows in properties.values() for v in rows]
    assets = {"structures.csv": csv_bytes(data), "edits.csv": csv_bytes(edits)}
    result = dict(
        format="ligopt-graph-replay-1",
        rdkit=rdBase.rdkitVersion,
        descriptor="RDKit Crippen MolLogP on the submitted graph, not measured logD.",
        scopes=summary,
        constraints=constraints,
        structures=len(data),
        edits=len(edits),
        locked=sorted(locked),
        graphs=len({r["smiles"] for r in data}),
        api_requests=0,
        docking_calls=0,
        artifacts={k: sha(v) for k, v in assets.items()},
    )
    assets["audit.json"] = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    return assets, result


def audit(root, out, check):
    require(not out.is_symlink(), "symbolic output")
    assets, result = build(root)
    if check:
        require(
            all((out / k).read_bytes() == raw for k, raw in assets.items()),
            "chemical structure audit differs",
        )
    else:
        require(not out.exists(), "use a new graph audit directory")
        with tempfile.TemporaryDirectory(dir=out.parent) as td:
            tmp = Path(td) / "graphs"
            tmp.mkdir()
            for name, raw in assets.items():
                (tmp / name).write_bytes(raw)
            tmp.rename(out)
    print(
        "VERIFIED",
        result["edits"],
        "edits",
        result["structures"],
        "structures",
        result["graphs"],
        "distinct graphs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    audit(args.root.resolve(), args.output, args.audit)
