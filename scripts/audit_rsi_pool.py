"""Independent ABL1 shortlist audit. Freeze the entire union and submit at most one new nominee."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem
from run_rsi_study import freeze

from ligand_opt.chemistry import apply_edit, assess, canonical, molecule
from ligand_opt.edit_policy import digest
from ligand_opt.harness_stages import unassigned_stereo
from ligand_opt.models import Edit, Task
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, source_sha256, versions

# No post-selection worker can be run before the choice is written. No retries for bad scores.
SEARCH = {
    "primary": (2026, 2),
    "second": (2030, 2),
    "stability1": (4019, 4),
    "stability2": (7117, 4),
}
REVIEW = {
    "trial1": (2027, 2),
    "trial2": (2028, 2),
    "trial3": (2029, 2),
    "effort4": (2027, 4),
    "new1": (8819, 8),
    "new2": (19387, 8),
    "new3": (30427, 8),
}
ALERT = Chem.MolFromSmarts("[#7,#8]-[#9,#17,#35]")


def pool_inputs(wide, previous):
    protocol = read(wide / "protocol.json")
    if (
        list(protocol["arms"]) != ["original", *[f"v{i}" for i in range(6)], "fixed"]
        or protocol["threshold"] != 0.5
    ):
        raise ValueError("Expected all eight frozen ABL1 comparisons")
    task = Task.model_validate(read(wide / "original/run/protocol.json")["task"])
    baseline = canonical(task.initial_ligand.smiles)
    if (
        task.target.pdb_id != "1IEP"
        or task.target.uniprot_id != "P00520"
        or task.min_improvement != 0.5
        or task.docking.exhaustiveness != 2
        or sha256(task.target.assays) != protocol["assays"]
        or sha256(task.target.references) != protocol["references"]
    ):
        raise ValueError("Unexpected target or criteria")
    exclusions = set()
    for archive in previous:
        summary = read(archive / "summary.json")
        if (
            summary["status"] != "completed"
            or read(archive / "protocol.json")["receptor_sha256"] != protocol["assets"]["receptor"]
        ):
            raise ValueError("Wrong archive for exclusion")
        exclusions.add(canonical(summary["best_smiles"]))
    all_molecules = {}
    sources = {}
    for name in protocol["arms"]:
        folder = wide / name
        seal = read(folder / "seal.json")
        if seal["row"]["arm"] != name or seal["row"]["policy"] != protocol["arms"][name]:
            raise ValueError("Missing or incorrect arm")
        for k in ("run/trajectory.jsonl", "run/protocol.json", "run/summary.json"):
            if seal["files"][k] != sha256(folder / k):
                raise ValueError("Source changed")
        if read(folder / "run/protocol.json")["task"] != task.model_dump(mode="json"):
            raise ValueError("Non-equivalent docking task")
        sources[name] = sha256(folder / "seal.json")
        exclusions.add(canonical(read(folder / "run/summary.json")["best_smiles"]))
        # Read identities, lineage and inclusion flags only. Never use the previous review scores.
        for r in lines(folder / "run/trajectory.jsonl"):
            if r["status"] not in ("not_shortlisted", "ok", "failed") or r["is_initial"]:
                continue
            smiles = r["smiles"]
            if (
                not r["feasible"]
                or apply_edit(r["parent_smiles"], Edit.model_validate(r["edit"])) != smiles
            ):
                raise ValueError("Wrong edit or eligibility")
            all_molecules.setdefault(smiles, []).append(
                dict(
                    arm=name,
                    cid=r["candidate_id"],
                    parent=r["parent_id"],
                    edit=r["edit"],
                    shortlisted=r["status"] != "not_shortlisted",
                )
            )
    exclusions.discard(baseline)
    members = {"c0000": dict(smiles=baseline, origins=[], previously_shortlisted=False)}
    omitted = []
    for smiles, origins in sorted(all_molecules.items()):
        mol = molecule(smiles)
        if not assess(smiles, baseline, task.constraints)["feasible"]:
            raise ValueError("Structure no longer satisfies the original constraints")
        reason = (
            "prior_submission"
            if smiles in exclusions
            else "new_hetero_halogen"
            if mol.HasSubstructMatch(ALERT)
            else "unspecified_stereo"
            if unassigned_stereo(mol)
            else None
        )
        if reason:
            omitted.append(dict(smiles=smiles, reason=reason, origins=origins))
        else:
            members[f"c{len(members):04d}"] = dict(
                smiles=smiles,
                origins=origins,
                previously_shortlisted=any(r["shortlisted"] for r in origins),
            )
    return task, dict(
        arms=sources,
        prior=[sha256(f / "summary.json") for f in previous],
        omissions=omitted,
        members=members,
        unique=len(all_molecules),
    )


def measure(job):
    root, wide, task, role, cid, smiles, audit = job
    seed, effort = {**SEARCH, **REVIEW}[role]
    task = task.model_copy(deep=True)
    task.docking.exhaustiveness = effort
    folder = root / role / cid
    receipt = root / "receipts" / role / (cid + ".json")
    engine = PairedDocking(root / "cache", task, create=not audit)
    if role in REVIEW and not (root / "locked.json").is_file():
        raise ValueError("Refuse an unlocked comparison")
    if not audit and not receipt.is_file():
        if folder.exists():
            if (root / (role + ".json")).is_file() or folder.is_symlink():
                raise ValueError("Cannot replace committed calculation")
            (root / "interrupted").mkdir(exist_ok=True)
            os.rename(folder, root / "interrupted" / (role + cid + uuid.uuid4().hex))
        request = dict(smiles=smiles, seed=seed + 1, task=task.model_dump(mode="json"))
        key = digest([engine.assets, request])
        source = wide / "cache" / key
        if source.is_dir() and not (engine.root / key).exists():
            (engine.root / key).symlink_to(source, target_is_directory=True)
        engine(smiles, task, folder, seed)
        freeze(receipt, engine.receipts[0])
    log = read(receipt)
    data = engine.verify(folder, log, smiles, task, seed)
    ok = data["status"] == "ok"
    if ok:
        verified_pose(
            folder.parent,
            cid,
            task.model_dump(mode="json"),
            seed,
            dict(smiles=smiles, score=data["score"]),
        )
    if not ok and cid == "c0000":
        raise ValueError("No paired baseline")
    return dict(
        id=cid,
        status=data["status"],
        score=data.get("score") if ok else None,
        receipt=log,
        rmsd=data.get("reference_pose_rmsd_angstrom") if cid == "c0000" else None,
    )


def gate(primary, second, cutoff):
    return {
        k: min(first, second[k])
        for k, first in primary.items()
        if k != "c0000"
        and first is not None
        and first >= cutoff
        and second.get(k) is not None
        and second[k] >= cutoff
    }


def choose(scores, cutoff):
    """A missing worker cannot improve a rank. Never inspect post-selection scores here."""
    if set(scores) != set(SEARCH):
        raise ValueError("Expected just the prespecified search stages")
    dual = gate(scores["primary"], scores["second"], cutoff)
    stability = {}
    for cid, both in dual.items():
        values = [scores[k].get(cid) for k in ("stability1", "stability2")]
        if None not in values:
            stability[cid] = min(both, *values)
    # Keep the two original cutoffs. Additional seeds only rank molecules passing both.
    pick = min(
        stability,
        key=lambda cid: (-stability[cid], -dual[cid], -scores["primary"][cid], cid),
        default="c0000",
    )
    return pick, stability


def export(root, members, scores, locked, result, audit):
    rows = []
    for cid, m in members.items():
        rows.append(
            dict(
                id=cid,
                smiles=m["smiles"],
                selected=cid == locked["selected"],
                previous_shortlist=m["previously_shortlisted"],
                origins="|".join(r["arm"] + "/" + r["cid"] for r in m["origins"]),
                **{k: g.get(cid) for k, g in scores.items()},
                rank_min=locked["ranking"].get(cid),
            )
        )
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    sdf = io.StringIO()
    with Chem.SDWriter(sdf) as stream:
        for row in rows:
            if row["id"] == "c0000" or row["selected"]:
                mol = next(iter(Chem.SDMolSupplier(str(root / "primary" / row["id"] / "best.sdf"))))
                mol.SetProp("_Name", "ABL1-pool-" + row["id"])
                for k, v in row.items():
                    if v is not None:
                        mol.SetProp(k, str(v))
                mol.SetProp("joint_pass", str(result["original_pass"] and row["selected"]))
                mol.SetProp("fresh_pass", str(result["fresh_pass"] and row["selected"]))
                stream.write(mol)
    for filename, data in [("pool.csv", buf), ("locked.sdf", sdf)]:
        file = root / filename
        wire = data.getvalue().encode()
        if file.exists() or audit:
            if file.read_bytes() != wire:
                raise ValueError("Export differs from the frozen selection")
        else:
            staged = file.with_suffix(".part")
            staged.write_bytes(wire)
            os.replace(staged, file)


def run(root, wide, previous, workers, audit):
    task, inputs = pool_inputs(wide, previous)
    engine = PairedDocking(root / "cache", task, create=not audit)
    if engine.assets != read(wide / "protocol.json")["assets"]:
        raise ValueError("The original docking engine is required")
    members = inputs["members"]
    cutoff = task.min_improvement
    freeze(root / "inputs.json", inputs, audit=audit)
    freeze(
        root / "protocol.json",
        dict(
            inputs=sha256(root / "inputs.json"),
            task=task.model_dump(mode="json"),
            assets=engine.assets,
            versions=versions(),
            driver=sha256(Path(__file__)),
            engine=source_sha256(),
            search={k: list(s) for k, s in SEARCH.items()},
            review={k: list(s) for k, s in REVIEW.items()},
            selection="All unique feasible non-submitted survivors. Require >=0.5 on both primary and second. Rank by minimum of all four search gains, then two, first, lowest ID. No reselection.",
            interpretation="Separate local shortlist audit. Fixed receptor. Do not train, promote or infer experimental efficacy from the pool.",
        ),
        audit=audit,
    )
    print("BOUND", len(members) - 1, "candidates", len(inputs["omissions"]), "omitted", flush=True)
    outcomes = {}
    scores = {}
    receipts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:

        def stage(role, selected):
            ids = ["c0000", *sorted(set(selected) - {"c0000"})]
            jobs = [(root, wide, task, role, cid, members[cid]["smiles"], audit) for cid in ids]
            values = {}
            for index, row in enumerate(pool.map(measure, jobs), 1):
                values[row["id"]] = row
                receipts.append(row["receipt"])
                if index % 25 == 0:
                    print(role, index, "/", len(jobs), flush=True)
            baseline = values["c0000"]["score"]
            deltas = {
                cid: None if r["score"] is None else baseline - r["score"]
                for cid, r in values.items()
            }
            scores[role] = deltas
            detail = dict(workers=values, delta=deltas)
            freeze(root / (role + ".json"), detail, audit=audit)
            outcomes[role] = dict(
                evaluated=len(values),
                baseline=baseline,
                rmsd=values["c0000"]["rmsd"],
                passed=sum(x is not None and x >= cutoff for x in deltas.values()),
                failed=sum(x is None for x in deltas.values()),
                sha256=sha256(root / (role + ".json")),
            )
            print(
                role,
                len(values),
                "calls",
                outcomes[role]["passed"],
                "passed",
                outcomes[role]["failed"],
                "failed",
                flush=True,
            )

        stage("primary", members)
        stage("second", [k for k, v in scores["primary"].items() if v is not None and v >= cutoff])
        dual = gate(scores["primary"], scores["second"], cutoff)
        for key in ("stability1", "stability2"):
            stage(key, dual)
        pick, ranking = choose(scores, cutoff)
        locked = dict(
            protocol=sha256(root / "protocol.json"),
            stages=dict(outcomes),
            ranking=ranking,
            selected=pick,
            smiles=members[pick]["smiles"],
        )
        freeze(root / "locked.json", locked, audit=audit)
        for role in REVIEW:
            stage(role, [pick])
    if len({r["key"] for r in receipts}) != len(receipts):
        raise ValueError("Repeated worker request")
    gains = {role: d.get(pick) for role, d in scores.items()}

    def passed(names):
        return pick != "c0000" and all(gains[k] is not None and gains[k] >= cutoff for k in names)

    missed = [k for k in dual if not members[k]["previously_shortlisted"]]
    result = dict(
        locked=sha256(root / "locked.json"),
        selected=pick,
        smiles=members[pick]["smiles"],
        origins=members[pick]["origins"],
        gains=gains,
        stages=outcomes,
        unique=inputs["unique"],
        tested=len(members) - 1,
        omitted=len(inputs["omissions"]),
        prior_shortlisted=sum(m["previously_shortlisted"] for m in members.values()),
        both=len(dual),
        missed=missed,
        original_pass=passed(["primary", "second", "trial1", "trial2", "trial3", "effort4"]),
        fresh_pass=passed(["new1", "new2", "new3"]),
        all_pass=passed(scores),
        calls=len(receipts),
        shared=sum(r["cache_hit"] for r in receipts),
        failed=sum(r["status"] != "ok" for r in receipts),
    )
    freeze(root / "workers.json", receipts, audit=audit)
    export(root, members, scores, locked, result, audit)
    freeze(root / "results.json", result, audit=audit)
    print("LOCKED", pick, gains, "counts", result["calls"], result["shared"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wide", required=True, type=Path)
    p.add_argument("--previous", nargs="+", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    root = args.output.resolve()
    if not args.audit:
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("r" if args.audit else "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            root,
            args.wide.resolve(),
            [a.resolve() for a in args.previous],
            args.workers,
            args.audit,
        )
