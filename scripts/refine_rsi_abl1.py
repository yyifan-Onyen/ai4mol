"""Prospective, paired ABL1 follow-up on *new* children. No model calls or cross-target claims."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

from rdkit import Chem
from run_rsi_study import freeze

from ligand_opt.chemistry import apply_edit, assess, canonical
from ligand_opt.edit_policy import digest, make_policy, rank, sites, validate_policy
from ligand_opt.harness_stages import candidate_menu
from ligand_opt.models import Edit, Task
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, source_sha256, versions

PARENTS, WIDTH, WAVES = 6, 8, 3
ARMS = ("frozen", "rolling")
SCREEN = {"primary": (2026, 2), "second": (2030, 2)}
TIEBREAK = {"stability1": (4019, 4), "stability2": (7117, 4)}
REVIEW = {
    "trial1": (2027, 2),
    "trial2": (2028, 2),
    "trial3": (2029, 2),
    "effort4": (2027, 4),
    "fresh1": (51031, 8),
    "fresh2": (61279, 8),
    "fresh3": (79943, 8),
}
STAGES = {**SCREEN, **TIEBREAK, **REVIEW}


def valid_pair(scores):
    return all(v is not None for v in scores)


def robust(scores):
    return min(scores) if valid_pair(scores) else None


def credit(parent, child):
    """Both seeds count, including weak first poses. Infrastructure errors have no label."""
    if len(parent) != 2 or len(child) != 2:
        raise ValueError("Expected matched two-seed comparisons")
    if not valid_pair(child):
        return None
    return max(-1.0, min(1.0, min(p - c for p, c in zip(parent, child, strict=True))))


def origin(pool, exclusions):
    config = read(pool / "protocol.json")
    inputs = read(pool / "inputs.json")
    task = Task.model_validate(config["task"])
    base = canonical(task.initial_ligand.smiles)
    assets = PairedDocking(pool / "cache", task, create=False).assets
    data = {k: read(pool / (k + ".json")) for k in SCREEN}
    if (
        config["inputs"] != sha256(pool / "inputs.json")
        or task.target.pdb_id != "1IEP"
        or task.target.uniprot_id != "P00520"
        or task.min_improvement != 0.5
        or task.docking.exhaustiveness != 2
        or task.docking.conformer_fallback is not None
        or any(config["assets"][k] != assets[k] for k in ("receptor", "reference", "tools"))
        or any(list(v) != config["search"][k] for k, v in SCREEN.items())
        or inputs["members"]["c0000"]["smiles"] != base
    ):
        raise ValueError("Non-equivalent prior ABL1 inputs")
    banned = {r["smiles"] for r in chain(inputs["members"].values(), inputs["omissions"])}
    exclude = []
    for folder in sorted(set(exclusions)):
        p = read(folder / "protocol.json")
        if (
            p["receptor_sha256"] != assets["receptor"]
            or canonical(p["task"]["initial_ligand"]["smiles"]) != base
        ):
            raise ValueError("Wrong exclusion target")
        path = folder / "trajectory.jsonl"
        banned.update(canonical(r["smiles"]) for r in lines(path) if r.get("smiles"))
        exclude.append(sha256(path))
    pool_scores = {}
    for k, score in data.items():
        values = score["workers"]
        baseline = values["c0000"]["score"]
        if any(
            score["delta"][cid] != (None if row["score"] is None else baseline - row["score"])
            for cid, row in values.items()
        ):
            raise ValueError("Invalid source score")
        pool_scores[k] = score["delta"]
    eligible = [
        c
        for c in pool_scores["second"]
        if c != "c0000" and valid_pair([pool_scores[k].get(c) for k in SCREEN])
    ]
    chosen = sorted(
        eligible,
        key=lambda c: (-min(pool_scores[k][c] for k in SCREEN), -pool_scores["primary"][c], c),
    )[:PARENTS]
    if len(chosen) != PARENTS or any(
        min(pool_scores[k][c] for k in SCREEN) >= task.min_improvement for c in chosen
    ):
        raise ValueError("Expected the negative source screen and six eligible starting points")
    parents = {}
    for cid in ["c0000", *chosen]:
        smi = inputs["members"][cid]["smiles"]
        if not assess(smi, base, task.constraints)["feasible"]:
            raise ValueError("Infeasible starting point")
        scores = []
        for k, (seed, _) in SCREEN.items():
            path = pool / k / cid
            old = data[k]["workers"][cid]
            expected = dict(smiles=smi, score=old["score"])
            receipt = old["receipt"]
            if receipt["result_sha256"] != sha256(path / "docking.json") or receipt[
                "request_sha256"
            ] != sha256(path / "request.json"):
                raise ValueError("Source pose or request changed")
            verified_pose(pool / k, cid, config["task"], seed, expected)
            scores.append(old["score"])
        if cid != "c0000":
            parents[cid] = dict(
                candidate_id=cid,
                smiles=smi,
                scores=scores,
                contacts=read(pool / "second" / cid / "docking.json")["contacts"],
            )
        else:
            baseline = scores
    plan = dict(
        format="abl1-paired-follow-up-1",
        task=config["task"],
        assets=assets,
        baseline=baseline,
        parents=parents,
        banned=sorted(banned),
        excluded_searches=exclude,
        source={
            p: sha256(pool / p)
            for p in ["protocol.json", "inputs.json", "primary.json", "second.json"]
        },
        engine=source_sha256(),
        driver=sha256(Path(__file__)),
        versions=versions(),
        waves=WAVES,
        per_parent=WIDTH,
        arms=list(ARMS),
        stages={k: list(v) for k, v in STAGES.items()},
        ranking="Fixed starts by maximin prior screening gain. Rank new carbon attachments on secondary parent geometry. Explore second slot. First wave identical.",
        feedback="Fit cumulative parent-and-wave-centered ridge on clipped worst within-seed gain over the true parent. No post-lock data.",
        lock="Require both search gains >=0.5. Rank by minimum over four seeds, then two-seed minimum, first gain, and canonical SMILES. Lock at most one per arm.",
        confirmation="Keep 2027-2029 and 2027 at effort 4. Also check three fresh effort 8 seeds. All must meet 0.5. No replacement.",
        scope="Same ABL1, retrospective choice of starts, new prospective children. Diagnostic only. No release promotion.",
        api_requests=0,
    )
    return plan, task


def propose(task, plan, history, policy):
    initial = canonical(task.initial_ligand.smiles)
    seen = set(plan["banned"]) | {r["smiles"] for r in history}
    proposals = []
    for cid, parent in plan["parents"].items():
        table = sites(parent)
        menu, _ = candidate_menu(parent, initial, task.constraints, history, seen)
        options = {k: v for k, v in menu.items() if k[0] == "attach" and table[k[1]][0] != "other"}
        picks = rank(parent, history, options, plan["per_parent"], policy, 2026, explore=True)
        if len(picks) != plan["per_parent"]:
            raise ValueError("Insufficient choices for a matched cohort")
        for pick in picks:
            edit = Edit(
                **{k: pick[k] for k in ("operation", "atom_index", "fragment_smiles")},
                rationale="Frozen local paired ranking",
            )
            smi = apply_edit(parent["smiles"], edit)
            if smi in seen or not assess(smi, initial, task.constraints)["feasible"]:
                raise ValueError("Invalid, redundant or infeasible proposal")
            seen.add(smi)
            proposals.append(
                dict(
                    parent_id=cid,
                    smiles=smi,
                    edit=edit.model_dump(),
                    features=list(pick["features"]),
                    rank=pick["rank_score"],
                    probe=pick["exploration"],
                )
            )
    return proposals


def measure(args):
    root, task, role, cid, smi, audit = args
    if role in REVIEW and not (root / "lock.json").is_file():
        raise ValueError("Submission must be locked first")
    seed, effort = STAGES[role]
    task = task.model_copy(deep=True)
    task.docking.exhaustiveness = effort
    engine = PairedDocking(root / "cache", task, create=not audit)
    folder = root / role / cid
    receipt = root / "receipts" / role / (cid + ".json")
    if not audit and not receipt.exists():
        if folder.is_symlink():
            raise ValueError("Unexpected worker link")
        if folder.exists():
            backup = root / "interrupted" / (role + cid + uuid.uuid4().hex)
            backup.parent.mkdir(exist_ok=True)
            os.rename(folder, backup)
        engine(smi, task, folder, seed)
        freeze(receipt, engine.receipts[0])
    log = read(receipt)
    result = engine.verify(folder, log, smi, task, seed)
    score = None
    if result["status"] == "ok":
        score = result["score"]
        verified_pose(
            root / role, cid, task.model_dump(mode="json"), seed, dict(smiles=smi, score=score)
        )
    elif cid == "c0000":
        raise ValueError("No paired baseline")
    return dict(role=role, cid=cid, score=score, receipt=log)


def compare(root, task, cohort, roles, workers, audit):
    jobs = [(root, task, k, cid, smi, audit) for cid, smi in cohort.items() for k in roles]
    out = {cid: {} for cid in cohort}
    if not jobs:
        return out
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(measure, jobs), 1):
            out[r["cid"]][r["role"]] = r
            if i % 30 == 0 or i == len(jobs):
                print("verified", i, "/", len(jobs), flush=True)
    return out


def deltas(results, cid, roles):
    return [
        None
        if (score := results[cid][k]["score"]) is None
        else results["c0000"][k]["score"] - score
        for k in roles
    ]


def nominate(eligible, results, members, threshold):
    if any(k in REVIEW for values in results.values() for k in values):
        raise ValueError("Cannot rank from post-lock scores")
    ranking = []
    for cid in eligible:
        search = deltas(results, cid, SCREEN)
        if robust(search) is None or min(search) < threshold:
            raise ValueError("Ineligible nominee")
        checks = deltas(results, cid, TIEBREAK)
        if valid_pair(checks):
            ranking.append((min(search + checks), min(search), search[0], members[cid], cid))
    ordered = sorted(ranking, key=lambda r: (-r[0], -r[1], -r[2], r[3]))
    return dict(
        selected=ordered[0][-1] if ordered else "c0000",
        dual=len(eligible),
        ranking=[dict(id=c, minimum=s, dual=d, first=f) for s, d, f, _, c in ordered],
    )


def export(root, plan, history, results, members, lock, audit):
    threshold = plan["task"]["min_improvement"]
    records = []
    summary = {}
    for arm, items in history.items():
        selected = lock[arm]["selected"]
        seed_deltas = deltas(results, selected, REVIEW) if selected != "c0000" else []
        checks = bool(seed_deltas and valid_pair(seed_deltas) and min(seed_deltas) >= threshold)
        summary[arm] = dict(
            selected=selected,
            dual=lock[arm]["dual"],
            confirmation_gains=seed_deltas,
            confirmed=checks,
        )
        for r in items:
            cid = r["cid"]
            records.append(
                dict(
                    arm=arm,
                    wave=r["wave"],
                    cid=cid,
                    parent_id=r["parent_id"],
                    smiles=members[cid],
                    atom=r["edit"]["atom_index"],
                    fragment=r["edit"]["fragment_smiles"],
                    rank=r["rank"],
                    exploration=r["probe"],
                    parent_credit=r["credit"],
                    dual=r["dual"],
                    locked=cid == selected,
                    confirmed=cid == selected and checks,
                    **{
                        k: deltas(results, cid, [k])[0] if k in results[cid] else None
                        for k in STAGES
                    },
                )
            )
    logs = [v["receipt"] for data in results.values() for v in data.values()]
    calls = len(logs)
    if len({r["key"] for r in logs}) != calls:
        raise ValueError("Redundant worker")
    freeze(root / "workers.json", logs, audit=audit)
    buf, poses = io.StringIO(), io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
    with Chem.SDWriter(poses) as sd:
        for cid, smi in members.items():
            if results[cid]["second"]["score"] is None:
                continue
            (m,) = Chem.SDMolSupplier(str(root / "second" / cid / "best.sdf"), removeHs=False)
            if canonical(Chem.MolToSmiles(Chem.RemoveHs(m))) != smi or not m.GetConformer().Is3D():
                raise ValueError("Wrong pose for export")
            m.SetProp("_Name", cid)
            m.SetProp("id", cid)
            m.SetProp("smiles", smi)
            m.SetIntProp("seed", SCREEN["second"][0])
            m.SetProp("arms", ",".join(r["arm"] for r in records if r["cid"] == cid))
            for key, entry in results[cid].items():
                if entry["score"] is not None:
                    m.SetDoubleProp("delta_" + key, deltas(results, cid, [key])[0])
            sd.write(m)
    hashes = {}
    for name, stream in (("new_children.csv", buf), ("new_children.sdf", poses)):
        path = root / name
        if not audit and not path.exists():
            path.write_bytes(stream.getvalue().encode())
        if path.read_bytes() != stream.getvalue().encode():
            raise ValueError("Changed export")
        hashes[name] = sha256(path)
    result = dict(
        summary=summary,
        logical_proposals=len(records),
        new_children=len(members) - 1,
        calls=calls,
        failed=sum(r["status"] != "ok" for r in logs),
        api_requests=0,
        workers=sha256(root / "workers.json"),
        exports=hashes,
        locked=sha256(root / "lock.json"),
    )
    freeze(root / "results.json", result, audit=audit)
    print("FINISHED", result, flush=True)


def run(root, pool, exclusions, workers, audit):
    plan, task = origin(pool, exclusions)
    freeze(root / "protocol.json", plan, audit=audit)
    baseline = canonical(task.initial_ligand.smiles)
    threshold = task.min_improvement
    members = {"c0000": baseline}
    lookup = {baseline: "c0000"}
    history = {arm: [] for arm in ARMS}
    results = {}
    samples = []
    lineage = []
    cold = validate_policy(make_policy(digest(plan)))
    policy = cold
    for wave in range(1, WAVES + 1):
        label = f"wave{wave}"
        freeze(root / f"{label}-policy.json", policy, audit=audit)
        proposals = {}
        new = dict(members) if wave == 1 else {}
        for arm in ARMS:
            p = policy if arm == "rolling" else cold
            proposals[arm] = propose(task, plan, history[arm], p)
            for r in proposals[arm]:
                smi = r["smiles"]
                if smi not in lookup:
                    cid = "c" + str(1000 + len(members))
                    lookup[smi] = cid
                    members[cid] = new[cid] = smi
                r.update(cid=lookup[smi], wave=wave, policy=p["sha256"])
        if wave == 1 and proposals["frozen"] != proposals["rolling"]:
            raise ValueError("Unmatched first wave")
        freeze(root / f"{label}-proposals.json", proposals, audit=audit)
        file = root / f"{label}.json"
        computed = compare(root, task, new, SCREEN, workers, audit or file.exists())
        results.update(computed)
        if [results["c0000"][k]["score"] for k in SCREEN] != plan["baseline"]:
            raise ValueError("Baseline drift")
        observations = {cid: [] for cid in plan["parents"]}
        for arm, batch in proposals.items():
            for r in batch:
                cid, parent = r["cid"], r["parent_id"]
                scores = [results[cid][k]["score"] for k in SCREEN]
                reward = credit(plan["parents"][parent]["scores"], scores)
                gains = deltas(results, cid, SCREEN)
                dual = valid_pair(gains) and min(gains) >= threshold
                r.update(credit=reward, gains=gains, dual=dual)
                if arm == "rolling" and reward is not None:
                    observations[parent].append([r["features"], reward])
            history[arm].extend(batch)
        shared = len(
            {r["cid"] for r in proposals["frozen"]} & {r["cid"] for r in proposals["rolling"]}
        )
        mark = dict(proposals=proposals, shared=shared, workers=computed)
        freeze(file, mark, audit=audit)
        print(
            label,
            "new",
            len(new) - int(wave == 1),
            "shared",
            shared,
            "dual",
            [sum(r["dual"] for r in rows) for rows in proposals.values()],
            flush=True,
        )
        samples.extend(dict(target="P00520", observations=obs) for obs in observations.values())
        lineage.append(digest(proposals["rolling"]))
        if wave < WAVES:
            policy = validate_policy(
                make_policy(digest(plan), wave, policy["sha256"], samples, lineage)
            )
    qualified = {arm: [r["cid"] for r in group if r["dual"]] for arm, group in history.items()}
    cohort = dict.fromkeys(chain.from_iterable(qualified.values()))
    tiebreak = {}
    if cohort:
        group = {cid: members[cid] for cid in ["c0000", *cohort]}
        tiebreak = compare(
            root, task, group, TIEBREAK, workers, audit or (root / "tiebreak.json").exists()
        )
        for cid, row in tiebreak.items():
            results[cid].update(row)
    freeze(root / "tiebreak.json", tiebreak, audit=audit)
    lock = {arm: nominate(group, results, members, threshold) for arm, group in qualified.items()}
    lock["protocol"] = sha256(root / "protocol.json")
    lock["inputs"] = {
        k: sha256(root / k)
        for k in [*(f"wave{i}.json" for i in range(1, WAVES + 1)), "tiebreak.json"]
    }
    freeze(root / "lock.json", lock, audit=audit)
    selected = dict.fromkeys(lock[a]["selected"] for a in ARMS if lock[a]["selected"] != "c0000")
    checks = {}
    if selected:
        group = {cid: members[cid] for cid in ["c0000", *selected]}
        checks = compare(
            root, task, group, REVIEW, workers, audit or (root / "reviews.json").exists()
        )
        for cid, row in checks.items():
            results[cid].update(row)
    freeze(root / "reviews.json", checks, audit=audit)
    export(root, plan, history, results, members, lock, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not args.audit:
        args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("r" if args.audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            args.output.resolve(),
            args.pool.resolve(),
            [p.resolve() for p in args.exclude],
            args.workers,
            args.audit,
        )
