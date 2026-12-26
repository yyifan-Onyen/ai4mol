"""Optional use of an immutable search policy in the original iterative proposal pool."""

from __future__ import annotations

from collections import deque

from .chemistry import apply_edit
from .edit_policy import rank, sites
from .harness_stages import candidate_menu
from .models import Edit


def children(parents, records, limit, policy, task, seed):
    """Round-robin whose candidate order is bounded by the inspected parent and prior edits."""
    known = {r["smiles"] for r in records.values() if r.get("smiles")}
    order, batches = {}, {p: [] for p in parents}
    initial = records["c0000"]["smiles"]
    for p in parents:
        parent = records[p]
        if parent["status"] != "ok" or not parent["feasible"]:
            raise ValueError("A ranked pool requires previously evaluated feasible parents")
        menu, _ = candidate_menu(parent, initial, task.constraints, records.values(), known)
        table = sites(parent)
        options = {k: v for k, v in menu.items() if k[0] == "attach" and table[k[1]][0] != "other"}
        order[p] = deque(rank(parent, records.values(), options, limit, policy, seed))
    count = 0
    while count < limit and any(order.values()):
        for p in parents:
            while order[p] and count < limit:
                row = order[p].popleft()
                edit = Edit(
                    operation=row["operation"],
                    atom_index=row["atom_index"],
                    fragment_smiles=row["fragment_smiles"],
                    rationale=f"Frozen pool rank v{policy['generation']} for {p}; "
                    f"geometry {row['prior']:+.4f}, memory {row['memory']:+.4f}, rank {row['rank_score']:+.4f}",
                )
                product = apply_edit(records[p]["smiles"], edit)
                if product in known:
                    continue
                known.add(product)
                batches[p].append(edit)
                count += 1
                break
    return [(p, edits) for p, edits in batches.items() if edits]
