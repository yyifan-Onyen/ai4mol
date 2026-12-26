"""A small, auditable ranking policy. Only search feedback can change its parameters."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .chemistry import FRAGMENTS, molecule

VERSION = "ligopt-edit-policy-1"
FRAGMENT_KEYS = tuple([*FRAGMENTS, "other"])
SITE = ("aromatic", "aliphatic", "other")
DISTANCE = ("near", "shell", "outside")
ENVIRONMENT = ("crowded", "exposed")
FEATURES = tuple(
    [f"fragment/{frag}" for frag in FRAGMENT_KEYS]
    + [f"site/{k}" for k in SITE]
    + [f"distance/{k}" for k in DISTANCE]
    + [f"packing/{k}" for k in ENVIRONMENT]
    + [f"site/{k}/{frag}" for k in SITE for frag in FRAGMENT_KEYS]
    + [f"distance/{k}/{frag}" for k in DISTANCE for frag in FRAGMENT_KEYS]
)
INDEX = {k: i for i, k in enumerate(FEATURES)}
PENALTY = 12.0


def digest(data):
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def make_policy(split_sha256, generation=0, previous=None, samples=(), lineage=()):
    """Fit a cumulative, task-centred ridge model on *within-search* parent comparisons."""
    weights = np.zeros(len(FEATURES))
    support = Counter()
    observations = 0
    targets = Counter(s["target"] for s in samples)
    if samples:
        gram = np.eye(len(FEATURES)) * PENALTY
        rhs = np.zeros(len(FEATURES))
        for sample in samples:
            pairs = sample["observations"]
            if not pairs:
                continue
            x = np.zeros((len(pairs), len(FEATURES)))
            y = np.zeros(len(pairs))
            for i, (keys, reward) in enumerate(pairs):
                x[i, [INDEX[k] for k in keys]] = 1
                y[i] = reward
                support.update(keys)
            # Equal total weight per target. Do not learn the absolute baseline of a target.
            scale = 4 * len(samples) / (len(targets) * targets[sample["target"]] * len(pairs))
            x -= x.mean(axis=0)
            y -= y.mean()
            gram += scale * (x.T @ x)
            rhs += scale * (x.T @ y)
            observations += len(pairs)
        weights = np.linalg.solve(gram, rhs)
    body = dict(
        format=VERSION,
        generation=generation,
        previous=previous,
        split=split_sha256,
        sources=digest(list(lineage)),
        tasks=len(samples),
        targets=len(targets),
        observations=observations,
        penalty=PENALTY,
        weights={k: round(float(w), 9) for k, w in zip(FEATURES, weights, strict=True)},
        support={k: support[k] for k in FEATURES},
    )
    return {**body, "sha256": digest(body)}


def validate_policy(value):
    """Accept bounded numeric weights and fixed feature names only, never imported instructions."""
    keys = {
        "format",
        "generation",
        "previous",
        "split",
        "sources",
        "tasks",
        "targets",
        "observations",
        "penalty",
        "weights",
        "support",
        "sha256",
    }
    if not isinstance(value, dict) or set(value) != keys or value["format"] != VERSION:
        raise ValueError("Unexpected edit policy format")

    def checksum(x):
        return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)

    if not all(checksum(value[k]) for k in ("split", "sources", "sha256")) or (
        value["previous"] is not None and not checksum(value["previous"])
    ):
        raise ValueError("Invalid policy lineage")
    if any(
        type(value[k]) is not int or value[k] < 0
        for k in ("generation", "targets", "tasks", "observations")
    ) or (
        bool(value["generation"]) != bool(value["previous"])
        or value["targets"] > value["tasks"]
        or value["penalty"] != PENALTY
    ):
        raise ValueError("Invalid edit policy counts")
    for label in ("weights", "support"):
        if not isinstance(value[label], dict) or set(value[label]) != set(FEATURES):
            raise ValueError("Unknown edit policy feature")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 10
        for x in value["weights"].values()
    ) or any(
        type(x) is not int or not 0 <= x <= value["observations"] for x in value["support"].values()
    ):
        raise ValueError("Invalid edit policy parameters")
    if value["sha256"] != digest({k: v for k, v in value.items() if k != "sha256"}):
        raise ValueError("Changed edit policy")
    return value


def load_policy(path: Path):
    if path.is_dir():
        from .rsi_release import release_policy

        return release_policy(path)
    return validate_policy(json.loads(path.read_text()))


def sites(parent):
    mol = molecule(parent["smiles"])
    geometry = {
        r["ligand_atom_index"]: r
        for r in parent.get("contacts", {}).get("ligand_atom_geometry", [])
    }
    values = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        row = geometry.get(idx)
        if not row or row["element"] != atom.GetSymbol():
            raise ValueError("Edit policy requires indexed geometry for the inspected parent")
        distance = float(row["nearest_distance_angstrom"])
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Non-finite site geometry")
        carbon = row["element"] == "C"
        site = ("aromatic" if atom.GetIsAromatic() else "aliphatic") if carbon else "other"
        shell = "near" if distance < 3.6 else "shell" if distance <= 4.6 else "outside"
        packing = "crowded" if row["protein_heavy_atoms_within_4A"] >= 4 else "exposed"
        values[idx] = (site, shell, packing, distance)
    return values


def features(site, op, fragment):
    kind, distance, environment, _ = site
    frag = fragment if op == "attach" and fragment in FRAGMENTS else "other"
    return (
        f"fragment/{frag}",
        f"site/{kind}",
        f"distance/{distance}",
        f"packing/{environment}",
        f"site/{kind}/{frag}",
        f"distance/{distance}/{frag}",
    )


def outcome(record, parent):
    """Infrastructure failures are not binding measurements. Use no post-submission scores."""
    if record["status"] == "ok":
        return float(np.clip(parent["score"] - record["score"], -1.0, 1.0))
    if record["status"] in {"invalid_edit", "constraint_failed", "invalid", "duplicate"}:
        return -1.0
    return None


def rank(parent, records, options, count, policy, seed, *, explore=False):
    """Use only inspected parent geometry, tried actions, and an immutable policy snapshot."""
    table = sites(parent)
    used_site = Counter()
    used_fragment = Counter()
    for row in records:
        if row.get("parent_id") == parent["candidate_id"]:
            used_site[row["edit"]["atom_index"]] += 1
            used_fragment[row["edit"]["fragment_smiles"]] += 1
    candidates = []
    for (op, idx), fragments in options.items():
        kind, _, _, distance = table[idx]
        for frag in fragments:
            keys = features(table[idx], op, frag)
            memory = sum(policy["weights"][k] for k in keys)
            # All arms use the same geometry prior, diversity and deterministic tie breaking.
            prior = -0.06 * min(abs(distance - 4.5), 4.0)
            carbon = op == "attach" and kind != "other"
            tie = digest([seed, parent["smiles"], op, idx, frag])
            candidates.append(
                dict(
                    operation=op,
                    atom_index=idx,
                    fragment_smiles=frag,
                    carbon=carbon,
                    prior=round(prior, 7),
                    memory=round(memory, 8),
                    distance=distance,
                    features=keys,
                    tie=tie,
                )
            )
    picks = []
    for slot in range(min(count, len(candidates))):
        # One exploration slot per training batch. Validation and reserved searches are greedy.
        probing = explore and slot == 1
        for row in candidates:
            i, f = row["atom_index"], row["fragment_smiles"]
            diversity = 0.18 * min(2, used_site[i]) + 0.12 * min(2, used_fragment[f])
            row["rank_score"] = round(row["prior"] + row["memory"] - diversity, 8)

        def key(row):
            return (not row["carbon"], 0 if probing else -row["rank_score"], row["tie"])

        chosen = min(candidates, key=key)
        candidates.remove(chosen)
        chosen["exploration"] = probing
        picks.append(chosen)
        used_site[chosen["atom_index"]] += 1
        used_fragment[chosen["fragment_smiles"]] += 1
    return picks


def hints(rows):
    return [
        {k: r[k] for k in ("operation", "atom_index", "fragment_smiles", "rank_score")}
        for r in rows
    ]
