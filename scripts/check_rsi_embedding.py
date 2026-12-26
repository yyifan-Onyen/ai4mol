"""Isolate one failed training preparation. Never replace an observation or use a reserve task."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from ligand_opt.docking import dock
from ligand_opt.models import Task
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, source_sha256, write_json


def verify(folder, cid, out):
    if not re.fullmatch("c[0-9]{4}", cid) or out.is_relative_to(folder):
        raise ValueError("Use an archived ID and a separate output")
    source = folder / "candidates" / cid
    seal = read(folder / "seal.json")
    protocol = read(folder / "protocol.json")
    req = read(source / "request.json")
    for path in (
        folder / "protocol.json",
        folder / "trajectory.jsonl",
        source / "docking.json",
        source / "request.json",
    ):
        if sha256(path) != seal["files"][str(path.relative_to(folder))]:
            raise ValueError("Changed input")
    candidate = {r["candidate_id"]: r for r in lines(folder / "trajectory.jsonl")}[cid]
    task = Task.model_validate(req["task"])
    if (
        seal["row"]["split"] != "experience"
        or protocol.get("review_plan")
        or protocol["method"] != "rsi"
        or req["task"] != protocol["task"]
        or req["smiles"] != candidate["smiles"]
        or req["seed"] != protocol["seed"] + 1
        or candidate["status"] != "failed"
        or not candidate["feasible"]
        or task.docking.conformer_fallback is not None
        or sha256(task.target.receptor_pdbqt) != protocol["receptor_sha256"]
        or read(source / "docking.json").get("error") != "3D conformer generation failed"
    ):
        raise ValueError("Expected an isolated training embedding failure")
    task.docking.conformer_fallback = "heavy_first"
    plan = dict(
        archive=sha256(folder / "seal.json"),
        candidate_id=cid,
        source=sha256(source / "request.json"),
        engine=source_sha256(),
        task=task.model_dump(mode="json"),
        seed=protocol["seed"],
        independent_diagnostic=True,
        used_for_learning=False,
        api_requests=0,
    )
    if out.exists():
        if read(out / "protocol.json") != plan:
            raise ValueError("Bound recovery input changed")
    else:
        out.mkdir(parents=True)
        write_json(out / "protocol.json", plan)
        dock(candidate["smiles"], task, out / cid, protocol["seed"])
    data = read(out / cid / "docking.json")
    if (
        data["status"] != "ok"
        or data["preparation"] != read(out / cid / "preparation.json")
        or data["preparation"]["status"] != "geometry_verified"
        or data["preparation"]["seed"] != req["seed"]
    ):
        raise ValueError("Did not verify a restored conformer")
    verified_pose(
        out,
        cid,
        plan["task"],
        protocol["seed"],
        dict(smiles=candidate["smiles"], score=data["score"]),
    )
    proof = dict(
        files={p.name: sha256(p) for p in sorted((out / cid).iterdir()) if p.is_file()},
        protocol=sha256(out / "protocol.json"),
        preparation=data["preparation"],
        status="ok",
        original=sha256(folder / "seal.json"),
        used_for_learning=False,
    )
    if (out / "proof.json").exists():
        if read(out / "proof.json") != proof:
            raise ValueError("Changed diagnostic")
    else:
        write_json(out / "proof.json", proof)
    print("RECOVERED", cid, proof["preparation"], "separate diagnostic only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.folder.resolve(), args.candidate, args.output.resolve())
