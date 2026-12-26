"""Bounded, auditable multi-round search. No post-submission scores are visible here."""

from __future__ import annotations

from .funnel import BATCH, edits, shortlist


def _children(parents, records, limit):
    """Allocate the fixed proposal budget fairly, including when one parent runs out."""
    choices = {p: edits(records[p]["smiles"]) for p in parents}
    quotas = dict.fromkeys(parents, 0)
    for _ in range(limit):
        available = [p for p in parents if quotas[p] < len(choices[p])]
        if not available:
            break
        quotas[min(available, key=quotas.get)] += 1
    return [(p, choices[p][: quotas[p]]) for p in parents if quotas[p]]


def _pick(rows, parents, limit):
    # Atom indices are local to a parent. Compare site diversity within each parent.
    by_parent = [shortlist([x for x in rows if x["parent_id"] == p], limit) for p in parents]
    return [ids[i] for i in range(limit) for ids in by_parent if i < len(ids)][:limit]


def _run(frozen, records, generate, score, begin, finish, *, context=None):
    """Replayable policy. Only the score callback can expose a newly docked score."""
    ranked = ["c0000"]
    pending = {}
    origin = {}
    selected = []
    rounds = []
    for no, (cap, limit) in enumerate(
        zip(frozen["edit_caps"], frozen["dock_caps"], strict=True), 1
    ):
        if not limit or not ranked:
            break
        parents = ranked[:2]
        begin(no, parents)
        fresh = []
        count = 0
        if context is not None:
            from .ranked_rounds import children

            actions = children(parents, records, cap, *context)
        else:
            actions = _children(parents, records, cap)
        for parent, choices in actions:
            count += len(choices)
            for row in generate(parent, choices):
                cid = row["candidate_id"]
                records[cid] = row
                if row["status"] in {"pending", "ok", "failed", "not_shortlisted"}:
                    if not row.get("feasible"):
                        raise ValueError("Infeasible child in round")
                    fresh.append(row)
                    origin[cid] = no
        ids = _pick(fresh, parents, limit)
        if len(ids) < limit:
            # Fill open slots using eligible, never-scored proposals from earlier rounds.
            old_parents = list(dict.fromkeys(r["parent_id"] for r in pending.values()))
            ids += _pick(list(pending.values()), old_parents, limit - len(ids))
        pending.update({r["candidate_id"]: r for r in fresh})
        picked = []
        for cid in ids:
            row = pending.pop(cid)
            picked.append(dict(id=cid, parent=row["parent_id"], origin=origin[cid]))
        scores = {}
        for cid in ids:
            value = score(cid)
            if value is not None:
                scores[cid] = value
        if ids and not scores:
            raise RuntimeError("Every docking in this round failed")
        ranked = sorted(scores, key=lambda cid: (scores[cid], cid))
        selected.extend(ids)
        summary = dict(
            number=no,
            parents=parents,
            proposed=count,
            eligible=len(fresh),
            picked=picked,
            leader=ranked[0] if ranked else None,
            remaining=len(pending),
        )
        finish(summary)
        rounds.append(summary)
    return selected, rounds


def run_rounds(session, advance):
    def generate(parent, choices):
        for i in range(0, len(choices), BATCH):
            batch = session.tool(
                "edit_ligand",
                dict(
                    parent_id=parent, edits=[edit.model_dump() for edit in choices[i : i + BATCH]]
                ),
            )
            if batch["unattempted_edits"]:
                raise RuntimeError("Round truncated")
            for row in batch["candidates"]:
                yield session.candidate(row["candidate_id"])

    def score(cid):
        result = session.tool("evaluate_candidate", {"candidate_id": cid})
        return result["score"] if result["status"] == "ok" else None

    def begin(i, parents):
        advance(f"round_{i}")
        if session.pool_policy:
            for cid in parents:
                if cid not in session.inspected:
                    session.tool("inspect_ligand", {"candidate_id": cid})
        session.decision("round_parents", number=i, parents=parents)

    return _run(
        session.selection_plan,
        {"c0000": session.initial},
        generate,
        score,
        begin,
        lambda summary: session.decision("round_result", **summary),
        context=(session.pool_policy, session.task, session.seed) if session.pool_policy else None,
    )


def replay(frozen, archive, *, context=None):
    """Rebuild round boundaries, parent choices, IDs, edits and scores in original order."""
    records = {"c0000": archive["c0000"]}

    def generate(parent, choices):
        for choice in choices:
            cid = f"c{len(records):04d}"
            row = archive.get(cid)
            if (
                not row
                or row.get("parent_id") != parent
                or row.get("parent_smiles") != records[parent]["smiles"]
                or row["edit"] != choice.model_dump()
            ):
                raise ValueError("Invalid round lineage or edit")
            yield row

    def score(cid):
        row = records[cid]
        if row["status"] not in {"ok", "failed"}:
            raise ValueError("Missing round score")
        return row.get("score") if row["status"] == "ok" else None

    if (context is None) != ("edit_policy_sha256" not in frozen):
        raise ValueError("Missing pool policy")
    ids, rounds = _run(
        frozen, records, generate, score, lambda *_: None, lambda _: None, context=context
    )
    if set(records) != set(archive):
        raise ValueError("Unexpected proposals in round archive")
    return ids, rounds
