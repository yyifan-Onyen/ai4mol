"""Run a prespecified post-lock reproducibility check on all selected ABL1 structures."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from audit_rsi_poses import cohort, deviation, load_pose
from learn_rsi_lineages import ARMS
from rdkit import Chem
from run_rsi_study import freeze

from ligand_opt.chemistry import assess, scaffold_query
from ligand_opt.edit_policy import digest
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, source_sha256, versions

N = 16
EFFORTS = (2, 4, 8)
PRIMARY = 4


def seeds(checksum):
    """Deterministic, domain-separated and tied to the old submission, independent of new scores."""
    values = []
    for index in range(N):
        value = int(digest(["abl1-after-lock-v1", checksum, index])[:12], 16)
        values.append(1_000_000 + value % 100_000_000)
    if len(set(values)) != N:
        raise ValueError("Repeated seed")
    return values


def plan(folder):
    task, members = cohort(folder)
    result = read(folder / "results.json")
    earlier = read(folder / "protocol.json")
    lock = read(folder / "lock.json")
    if (
        earlier["format"] != "abl1-lineage-1"
        or result["api_requests"]
        or result["locked"] != sha256(folder / "lock.json")
        or set(result["summary"]) != set(ARMS)
    ):
        raise ValueError("Wrong source experiment")
    eligible = {k: lock[k]["selected"] for k in ARMS}
    if any(result["summary"][arm]["selected"] != cid for arm, cid in eligible.items()):
        raise ValueError("Inconsistent locked candidates")
    selected = sorted(set(eligible.values()) - {"c0000"})
    initial = members["c0000"][0]
    if not selected or any(
        min(members[c][1:]) < task.min_improvement
        or not assess(members[c][0], initial, task.constraints)["feasible"]
        for c in selected
    ):
        raise ValueError("Expected locked, feasible dual-pass candidates")
    roster = {"c0000": initial, **{k: members[k][0] for k in selected}}
    panel = seeds(result["locked"])
    if set(panel) & {v[0] for v in earlier["stages"].values()}:
        raise ValueError("Seed was already used")
    spec = dict(
        format="abl1-stability-1",
        source={
            k: sha256(folder / k)
            for k in (
                "protocol.json",
                "results.json",
                "workers.json",
                "lock.json",
                "new_children.csv",
            )
        },
        engine=source_sha256(),
        driver=sha256(Path(__file__)),
        versions=versions(),
        task=earlier["task"],
        assets=earlier["assets"],
        arms=eligible,
        members=roster,
        primary_effort=PRIMARY,
        efforts=list(EFFORTS),
        seeds=panel,
        expected=len(panel) * len(roster) * len(EFFORTS),
        api_requests=0,
        goal="Report threshold pass counts out of 16 paired seeds, median and range per locked candidate at exhaustiveness 4. Show 2 and 8 as sensitivity checks on identical seeds. Keep failures in denominators and report missingness. No reselection, policy fitting or promotion.",
        geometry="Same 35 scaffold atoms in receptor frame. No fit or recentering. 2 A is descriptive only.",
    )
    return task, spec


def check(args):
    root, source, k, smi, seed, effort, audit = args
    task = source.model_copy(deep=True)
    task.docking.exhaustiveness = effort
    driver = PairedDocking(root / "cache", task, create=not audit)
    stage = f"seed{seed}_effort{effort}"
    path = root / stage / k
    evidence = root / "receipts" / stage / (k + ".json")
    if not audit and not evidence.exists():
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Unexpected worker link")
        if path.exists():
            backup = root / "interrupted" / (stage + k + uuid.uuid4().hex)
            backup.parent.mkdir(exist_ok=True)
            os.rename(path, backup)
        driver(smi, task, path, seed)
        freeze(evidence, driver.receipts[0])
    receipt = read(evidence)
    result = driver.verify(path, receipt, smi, task, seed)
    score = None
    if result["status"] == "ok":
        score = result["score"]
        verified_pose(
            root / stage, k, task.model_dump(mode="json"), seed, dict(score=score, smiles=smi)
        )
    return dict(
        cid=k,
        seed=seed,
        vina_seed=read(path / "request.json")["seed"],
        effort=effort,
        score=score,
        receipt=receipt,
    )


def summarize(rows):
    if len(rows) != N or len({r["seed"] for r in rows}) != N:
        raise ValueError("Incomplete seed panel")
    measured = [r for r in rows if r["gain"] is not None]
    values = [r["gain"] for r in measured]
    return dict(
        total=N,
        valid=len(values),
        missing=N - len(values),
        passed=sum(v >= 0.5 for v in values),
        median=median(values) if values else None,
        worst=min(values, default=None),
        best=max(values, default=None),
        both_near=sum(max(r["baseline_rmsd_A"], r["candidate_rmsd_A"]) <= 2 for r in measured),
        candidate_near=sum(r["candidate_rmsd_A"] <= 2 for r in measured),
        baseline_near=sum(r["baseline_rmsd_A"] <= 2 for r in measured),
    )


def export(root, task, proto, records, audit):
    core = scaffold_query(task.constraints)
    if core.GetNumAtoms() != core.GetNumHeavyAtoms() or core.GetNumAtoms() != 35:
        raise ValueError("Expected ABL1 35-heavy-atom core")
    members = proto["members"]
    _, ref, _ = load_pose(task.initial_ligand.reference_sdf, members["c0000"], core)
    poses = io.StringIO()
    by_id = {}
    with Chem.SDWriter(poses) as sd:
        for rec in records:
            cid, seed, e = rec["cid"], rec["seed"], rec["effort"]
            path = root / rec["receipt"]["stage"] / cid / "best.sdf"
            score = rec["score"]
            rmsd = None
            if score is not None:
                mol, xyz, _ = load_pose(path, members[cid], core)
                rmsd = deviation(xyz, ref)
                mol.SetProp("_Name", f"{cid}_{seed}_{e}")
                mol.SetProp("cid", cid)
                mol.SetIntProp("seed", seed)
                mol.SetIntProp("vina_seed", rec["vina_seed"])
                mol.SetIntProp("effort", e)
                mol.SetDoubleProp("score", score)
                mol.SetDoubleProp("core_rmsd_A", rmsd)
                mol.SetProp("pose_sha256", sha256(path))
                sd.write(mol)
            by_id[cid, seed, e] = dict(score=score, rmsd=rmsd, key=rec["receipt"]["key"])
    rows = []
    groups = {}
    for cid in sorted(set(members) - {"c0000"}):
        groups[cid] = {}
        for e in EFFORTS:
            cases = []
            for seed in proto["seeds"]:
                entry, base = (by_id[k, seed, e] for k in (cid, "c0000"))
                gain = (
                    None
                    if None in (entry["score"], base["score"])
                    else base["score"] - entry["score"]
                )
                cases.append(
                    dict(
                        cid=cid,
                        seed=seed,
                        vina_seed=seed % 2147483646 + 1,
                        effort=e,
                        baseline=base["score"],
                        score=entry["score"],
                        gain=gain,
                        passed=gain is not None and gain >= task.min_improvement,
                        baseline_rmsd_A=base["rmsd"],
                        candidate_rmsd_A=entry["rmsd"],
                        baseline_key=base["key"],
                        candidate_key=entry["key"],
                    )
                )
            rows.extend(cases)
            groups[cid][str(e)] = summarize(cases)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    hashes = {}
    for name, source in (("paired.csv", buffer), ("poses.sdf", poses)):
        f = root / name
        content = source.getvalue().encode()
        if not f.exists() and not audit:
            tmp = f.with_suffix(".partial")
            tmp.write_bytes(content)
            os.replace(tmp, f)
        if f.read_bytes() != content:
            raise ValueError("Changed release data")
        hashes[name] = sha256(f)
    summary = dict(
        protocol=sha256(root / "protocol.json"),
        workers=sha256(root / "workers.json"),
        n=len(records),
        failed=sum(r["score"] is None for r in records),
        comparisons=len(rows),
        summary=groups,
        artifacts=hashes,
        api_requests=0,
    )
    freeze(root / "results.json", summary, audit=audit)
    print(
        "VERIFIED",
        len(records),
        "jobs",
        len(rows),
        "pairs",
        summary["failed"],
        "failed",
        flush=True,
    )


def run(mode, source, out, workers):
    task, proto = plan(source)
    if mode == "plan":
        print("Locked", proto["arms"], "jobs", proto["expected"], "API 0")
        return
    audit = mode == "audit"
    if not audit:
        out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("r" if audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (out / "protocol.json").exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Unexpected output contents")
        freeze(out / "protocol.json", proto, audit=audit)
        jobs = [
            (out, task, k, smi, s, e, audit or (out / "workers.json").exists())
            for s in proto["seeds"]
            for e in EFFORTS
            for k, smi in proto["members"].items()
        ]
        records = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(check, jobs):
                records.append(row)
                if len(records) % 12 == 0:
                    print(len(records), "/", len(jobs), flush=True)
        if len({r["receipt"]["key"] for r in records}) != proto["expected"]:
            raise ValueError("Worker accounting mismatch")
        freeze(out / "workers.json", records, audit=audit)
        export(out, task, proto, records, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run", "audit"])
    parser.add_argument("--lineages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    src, out = args.lineages.resolve(), args.output.resolve()
    if src == out or src in out.parents or out in src.parents or args.output.is_symlink():
        raise ValueError("Use a dedicated output directory")
    run(args.mode, src, out, args.workers)
