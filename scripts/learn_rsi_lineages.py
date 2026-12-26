"""Factorial ABL1 development study. Update the parent population and the action model separately."""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import shutil
import tempfile
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np
from audit_rsi_poses import cohort
from rdkit.Chem import rdFingerprintGenerator
from refine_rsi_abl1 import (
    REVIEW,
    SCREEN,
    STAGES,
    TIEBREAK,
    compare,
    credit,
    deltas,
    export,
    nominate,
    robust,
)
from run_rsi_study import freeze

from ligand_opt.chemistry import apply_edit, assess, canonical, molecule
from ligand_opt.edit_policy import digest
from ligand_opt.harness_stages import candidate_menu
from ligand_opt.models import Edit
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, source_sha256, versions

# (reselect the parents, retrain the ranker). The same action space and batch size in all four cells.
ARMS = {
    "static": (False, False),
    "rank": (False, True),
    "parents": (True, False),
    "both": (True, True),
}
WAVES, PARENTS, WIDTH = 4, 6, 3
RIDGE = 0.25
NOVELTY = 0.35
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


@lru_cache(maxsize=8192)
def fingerprint(smiles):
    data = GENERATOR.GetCountFingerprintAsNumPy(molecule(smiles)).astype(float)
    data.setflags(write=False)
    return data


def vector(row):
    """Keep the local chemical change visible despite the large common scaffold."""
    before, after = map(fingerprint, (row["parent_smiles"], row["smiles"]))
    change = after - before
    size = np.linalg.norm(change)
    if size == 0:
        raise ValueError("No fingerprint change")
    return np.concatenate([change / size, after / np.linalg.norm(after)]) / np.sqrt(2)


def labelled(row):
    if len(row["gains"]) != 2:
        raise ValueError("Two screening gains required")
    y = robust(row["gains"])
    if any(v is not None and not np.isfinite(v) for v in row["gains"]):
        raise ValueError("Invalid gain")
    return y is not None


class Ranker:
    """Dual ridge regression, plus a feature coverage term only in the last slot of each batch."""

    def __init__(self, rows):
        samples = [r for r in rows if labelled(r)]
        if not samples or len({r["smiles"] for r in samples}) != len(samples):
            raise ValueError("Empty or duplicated observations")
        self.train = np.stack([vector(r) for r in samples])
        target = np.clip([min(r["gains"]) for r in samples], -2, 2)
        self.mean = float(target.mean())
        k = self.train @ self.train.T + RIDGE * np.eye(len(samples))
        self.factor = np.linalg.cholesky(k)
        self.coef = np.linalg.solve(self.factor.T, np.linalg.solve(self.factor, target - self.mean))
        self.state = dict(
            n=len(rows),
            labelled=len(samples),
            data=digest([[r["parent_smiles"], r["smiles"], r["gains"]] for r in samples]),
            mean=round(self.mean, 10),
            weights=self.coef.round(10).tolist(),
        )
        self.state["sha256"] = digest(self.state)

    def score(self, options):
        full = np.stack([vector(r) for r in options])
        cross = self.train @ full.T
        mean = self.mean + self.coef @ cross
        rem = np.sum(np.linalg.solve(self.factor, cross) ** 2, axis=0)
        novelty = np.sqrt(np.maximum(0, 1 - rem))
        if not np.isfinite(mean).all() or not np.isfinite(novelty).all():
            raise ValueError("Invalid ranking")
        return [
            dict(**r, estimate=round(float(m), 8), novelty=round(float(n), 8))
            for r, m, n in zip(options, mean, novelty, strict=True)
        ]


def parents(prior, history, adapt):
    """Retain four leaders and two from the last generation. No access to any other arm."""

    def ordered(rows):
        return sorted(
            [r for r in rows if labelled(r)],
            key=lambda r: (-min(r["gains"]), -r["gains"][0], r["smiles"]),
        )

    archive = ordered(prior + (history if adapt else []))
    if len(archive) < PARENTS:
        raise ValueError("Not enough parents")
    if not adapt or not history:
        return archive[:PARENTS]
    leaders = archive[: PARENTS - 2]
    last = max(r["wave"] for r in history)
    for row in ordered([r for r in history if r["wave"] == last]) + archive:
        if row["smiles"] not in {z["smiles"] for z in leaders}:
            leaders.append(row)
        if len(leaders) == PARENTS:
            break
    return leaders


def choose(options):
    if len(options) < WIDTH:
        raise ValueError("Insufficient unseen children for matched budget")
    batch = []
    rest = options.copy()
    for slot in range(WIDTH):
        explore = slot == WIDTH - 1
        ranking = {}
        for candidate in rest:
            i = candidate["edit"]["atom_index"]
            repeated = sum(r["edit"]["atom_index"] == i for r in batch)
            bonus = NOVELTY * candidate["novelty"] if explore else 0.0
            ranking[candidate["smiles"]] = round(candidate["estimate"] + bonus - 0.20 * repeated, 8)
        winner = min(rest, key=lambda r: (-ranking[r["smiles"]], r["smiles"]))
        rest.remove(winner)
        batch.append(dict(**winner, probe=explore, rank=ranking[winner["smiles"]]))
    return batch


def propose(task, excluded, prior, history, arm):
    adapt, retrain = ARMS[arm]
    selected = parents(prior, history, adapt)
    learner = Ranker(prior + (history if retrain else []))
    initial = canonical(task.initial_ligand.smiles)
    seen = set(excluded) | {r["smiles"] for r in history}
    batch = []
    offers = []
    for parent in selected:
        cid, smi = parent["cid"], parent["smiles"]
        mol = molecule(smi)
        opts = []
        menu, _ = candidate_menu(
            dict(candidate_id=cid, smiles=smi), initial, task.constraints, [], seen
        )
        for (op, i), fragments in sorted(menu.items()):
            site = mol.GetAtomWithIdx(i)
            if op != "attach" or not site.GetIsAromatic() or site.GetAtomicNum() != 6:
                continue
            for f in fragments:
                edit = Edit(
                    operation=op,
                    atom_index=i,
                    fragment_smiles=f,
                    rationale="Prospective aromatic carbon attachment",
                )
                child = apply_edit(smi, edit)
                if child in seen:
                    raise ValueError("Menu admitted a previously tested child")
                opts.append(
                    dict(
                        parent_id=cid,
                        parent_smiles=smi,
                        smiles=child,
                        edit=edit.model_dump(),
                        depth=parent["depth"] + 1,
                    )
                )
        scored = learner.score(opts)
        offers.append(dict(parent_id=cid, n=len(scored), sha256=digest(scored)))
        for pick in choose(scored):
            if (
                pick["smiles"] in seen
                or not assess(pick["smiles"], initial, task.constraints)["feasible"]
            ):
                raise ValueError("Invalid or repeated proposal")
            seen.add(pick["smiles"])
            batch.append(pick)
    return dict(model=learner.state, offers=offers, edits=batch)


def inputs(folder, workers):
    """Reconstruct the entire previous paired screen, including weak and failed actions."""
    task, molecules = cohort(folder)
    proto, summary = read(folder / "protocol.json"), read(folder / "results.json")
    if (
        len(molecules) != 206
        or summary["failed"]
        or any(r["dual"] for r in summary["summary"].values())
        or proto["stages"] != {k: list(x) for k, x in STAGES.items()}
        or summary["locked"] != sha256(folder / "lock.json")
    ):
        raise ValueError("Expected the unselected complete ABL1 screen")
    workers_by_id = compare(
        folder, task, {k: v[0] for k, v in sorted(molecules.items())}, SCREEN, workers, True
    )
    receipts = [v["receipt"] for job in workers_by_id.values() for v in job.values()]
    if receipts != read(folder / "workers.json"):
        raise ValueError("Unexpected prior worker order or receipt")
    initial = canonical(task.initial_ligand.smiles)
    records = {}
    with (folder / "new_children.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            cid, pid = row["cid"], row["parent_id"]
            smi, *gains = molecules[cid]
            before = proto["parents"][pid]["smiles"]
            edit = Edit(
                operation="attach",
                atom_index=int(row["atom"]),
                fragment_smiles=row["fragment"],
                rationale="Recheck prior action",
            )
            if (
                apply_edit(before, edit) != smi
                or deltas(workers_by_id, cid, SCREEN) != gains
                or not assess(smi, initial, task.constraints)["feasible"]
                or min(gains) >= task.min_improvement
            ):
                raise ValueError("Prior observation altered or ineligible")
            obs = dict(
                cid=cid, parent_id=pid, parent_smiles=before, smiles=smi, gains=gains, depth=0
            )
            if records.setdefault(cid, obs) != obs:
                raise ValueError("Multiple prior lineages for an observation")
    if len(records) != 205:
        raise ValueError("Wrong number of prior records")
    prior = [records[k] for k in sorted(records)]
    blocked = (
        set(proto["banned"])
        | {initial}
        | {r["smiles"] for r in prior}
        | {r["parent_smiles"] for r in prior}
    )
    data = dict(
        format="abl1-lineage-1",
        source={
            n: sha256(folder / n)
            for n in (
                "protocol.json",
                "results.json",
                "lock.json",
                "workers.json",
                "new_children.csv",
            )
        },
        scripts={
            n: sha256(Path(__file__).with_name(n))
            for n in (
                Path(__file__).name,
                "audit_rsi_poses.py",
                "refine_rsi_abl1.py",
                "run_rsi_study.py",
            )
        },
        engine=source_sha256(),
        versions=dict(**versions(), numpy=np.__version__),
        task=proto["task"],
        assets=proto["assets"],
        baseline=proto["baseline"],
        prior=digest(prior),
        banned=sorted(blocked),
        waves=WAVES,
        parents=PARENTS,
        per_parent=WIDTH,
        arms={a: list(t) for a, t in ARMS.items()},
        factors=["reselect_parents", "refit_ranker"],
        parent_rule="Maximum worst screen gain. Start at the top six archived children. When adaptive, keep four leaders plus two more from the last wave if available.",
        action_rule="Single allowed attachment at an aromatic carbon. Nearest identical product counted once. Last slot favors unseen features. Penalize repeating the same site.",
        model="Dual ridge on unit-normalized Morgan radius 2 product and change counts. Target is min paired gain over original, clipped to [-2,2] for ranking only. Failed workers give no training label.",
        ridge=RIDGE,
        novelty=NOVELTY,
        stages=proto["stages"],
        lock=proto["lock"],
        confirmation=proto["confirmation"],
        primary="Compare dual passes per 72 eligible attempts, then the locked confirmations. Report failures. One target. No promotion or retuning from this study.",
        scope="Prospective ABL1 development only, conditioned on prior exploratory screening. No clinical or activity claim.",
        api_requests=0,
    )
    baselines = {k: value["receipt"] for k, value in workers_by_id["c0000"].items()}
    return task, prior, blocked, data, baselines


def seed_baselines(source, root, receipts, audit):
    """Reuse only the two sealed original-ligand jobs. Never point writes at the source cache."""
    for rec in receipts.values():
        src = source / "cache" / rec["key"]
        dest = root / "cache" / rec["key"]
        if not audit and not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                shutil.copytree(src, Path(tmp) / "copy")
                os.rename(Path(tmp) / "copy", dest)
        if dest.is_symlink() or sha256(dest / "receipt.json") != rec["cache_sha256"]:
            raise ValueError("Original-ligand cache mismatch")


def plan_wave(task, prior, banned, history, wave):
    plans = {}
    for arm, past in history.items():
        if len(past) != (wave - 1) * PARENTS * WIDTH or any(r["wave"] >= wave for r in past):
            raise ValueError("Bad wave boundary")
        plans[arm] = propose(task, banned, prior, past, arm)
    if wave == 1 and len(set(map(digest, plans.values()))) != 1:
        raise ValueError("First wave must be shared")
    return plans


def close_screen(root, task, members, history, results, workers, audit):
    eligible = {a: [r["cid"] for r in group if r["dual"]] for a, group in history.items()}

    def stage(ids, roles, filename):
        task_file = root / filename
        batch = {}
        if ids:
            group = {cid: members[cid] for cid in ["c0000", *sorted(ids)]}
            batch = compare(root, task, group, roles, workers, audit or task_file.exists())
            for cid, data in batch.items():
                results[cid].update(data)
        freeze(task_file, batch, audit=audit)

    stage(set(chain.from_iterable(eligible.values())), TIEBREAK, "tiebreak.json")
    lock = {a: nominate(ids, results, members, task.min_improvement) for a, ids in eligible.items()}
    lock["protocol"] = sha256(root / "protocol.json")
    lock["inputs"] = {
        x: sha256(root / x)
        for x in [
            *(f"wave{w}-{k}.json" for w in range(1, WAVES + 1) for k in ("plan", "results")),
            "tiebreak.json",
        ]
    }
    freeze(root / "lock.json", lock, audit=audit)
    chosen = {lock[a]["selected"] for a in ARMS} - {"c0000"}
    stage(chosen, REVIEW, "reviews.json")
    return lock


def run(mode, source, root, workers):
    task, prior, blocked, protocol, baselines = inputs(source, workers)
    if mode == "plan":
        chosen = propose(task, blocked, prior, [], "static")
        print(
            "Verified",
            len(prior),
            "priors. First batch",
            len(chosen["edits"]),
            "edits. Total proposals",
            len(ARMS) * PARENTS * WIDTH * WAVES,
            "API 0",
        )
        return
    audit = mode == "audit"
    freeze(root / "protocol.json", protocol, audit=audit)
    seed_baselines(source, root, baselines, audit)
    members = {"c0000": canonical(task.initial_ligand.smiles)}
    index = {s: k for k, s in members.items()}
    history = {a: [] for a in ARMS}
    results = {}
    for wave in range(1, WAVES + 1):
        plans = plan_wave(task, prior, blocked, history, wave)
        new = dict(members) if wave == 1 else {}
        for s in sorted({r["smiles"] for plan in plans.values() for r in plan["edits"]}):
            if s not in index:
                cid = f"c{2000 + len(members):04d}"
                new[cid] = members[cid] = s
                index[s] = cid
        # Seal every arm's choices before evaluating any new structure in the wave.
        plan_file = root / f"wave{wave}-plan.json"
        freeze(plan_file, dict(plans=plans, new=new), audit=audit)
        file = root / f"wave{wave}-results.json"
        computed = compare(root, task, new, SCREEN, workers, audit or file.exists())
        results.update(computed)
        if not all(r["receipt"]["cache_hit"] for r in results["c0000"].values()):
            raise ValueError("Parent jobs were not reused")
        labelled_batches = {}
        for a, bundle in plans.items():
            parent_scores = {r["cid"]: r["gains"] for r in prior + history[a]}
            batch = []
            for row in bundle["edits"]:
                cid = index[row["smiles"]]
                gains = deltas(results, cid, SCREEN)
                outcome = robust(gains)
                parent = parent_scores[row["parent_id"]]
                # credit() consumes lower-is-better scores, so negate gains in the same frame.
                reward = (
                    None if outcome is None else credit([-g for g in parent], [-g for g in gains])
                )
                batch.append(
                    dict(
                        **row,
                        cid=cid,
                        wave=wave,
                        gains=gains,
                        credit=reward,
                        dual=outcome is not None and outcome >= task.min_improvement,
                    )
                )
            history[a].extend(batch)
            labelled_batches[a] = batch
        freeze(
            file,
            dict(plan=sha256(plan_file), measured=computed, observations=labelled_batches),
            audit=audit,
        )
        print(
            "Wave",
            wave,
            "new",
            len(new) - int(wave == 1),
            "passes",
            {a: sum(r["dual"] for r in b) for a, b in labelled_batches.items()},
            flush=True,
        )
    lock = close_screen(root, task, members, history, results, workers, audit)
    export(root, protocol, history, results, members, lock, audit)
    print("VERIFIED", len(members) - 1, "novel structures", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "run", "audit"])
    parser.add_argument("--refine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    root, source = args.output.resolve(), args.refine.resolve()
    if (
        root == source
        or source in root.parents
        or root in source.parents
        or args.output.is_symlink()
    ):
        raise ValueError("Require a dedicated output directory")
    if args.mode == "plan":
        return run(args.mode, source, root, args.workers)
    if args.mode == "run":
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "protocol.json").exists() and any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Unknown output contents")
    with (root / ".lock").open("r" if args.mode == "audit" else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode, source, root, args.workers)


if __name__ == "__main__":
    main()
