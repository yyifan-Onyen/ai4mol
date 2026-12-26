"""Task-scoped molecular examples. Only recorded measurements contribute to advice."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from .utils import utc_now


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


class MemoryBank:
    """Immutable episodes and a reproducible, non-binding online policy."""

    def __init__(self, root: Path, identity: dict):
        self.identity = identity
        self.scope = fingerprint(identity)
        self.path = root / "memory-bank" / self.scope
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise ValueError("Unsafe memory location")
        self.path.mkdir(parents=True, exist_ok=True)

    def append(self, episode):
        body = dict(episode, scope=self.scope, identity=self.identity)
        key = fingerprint(body)
        target = self.path / (key + ".json")
        with (self.path / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.is_symlink():
                raise ValueError("Invalid episode")
            if target.exists():
                if json.loads(target.read_text())["body"] != body:
                    raise ValueError("Changed memory")
                return key
            with tempfile.NamedTemporaryFile("w", dir=self.path, delete=False) as stream:
                json.dump(
                    dict(body=body, saved=utc_now()), stream, ensure_ascii=False, allow_nan=False
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stream.name, target)
        return key

    def snapshot(self):
        entries = []
        for file in self.path.glob("*.json"):
            if file.is_symlink() or file.stat().st_size > 2_000_000:
                raise ValueError("Invalid example")
            item = json.loads(file.read_text())
            body = item["body"]
            if (
                body["scope"] != self.scope
                or fingerprint(body) != file.stem
                or body["identity"] != self.identity
            ):
                raise ValueError("Memory checksum or scope mismatch")
            entries.append((item["saved"], file.stem, body))
        entries.sort()
        # Keep one sufficient record per measured input, even beyond the recent window.
        measurements = {}
        for _, _, episode in entries:
            for row in scored_rows(episode):
                measurements[measurement_key(row)] = {
                    k: row[k]
                    for k in ("design", "method", "condition", "hits", "total", "problems")
                    if k in row
                }
        evidence = list(measurements.values())
        policy = learn([dict(observations=evidence)])
        recent = [dict(id=key, **body) for _, key, body in entries[-6:]]
        ref = recent[-1].get("reflection") if recent else None
        return dict(
            scope=self.scope,
            episode_ids=[key for _, key, _ in entries],
            recent=recent,
            measurements=evidence,
            policy=policy,
            policy_sha256=fingerprint(
                dict(
                    policy=policy,
                    proposal=proposal(ref),
                    recent_actions=[r.get("actions", []) for r in recent],
                )
            ),
        )


def measurement_key(row):
    return row["design"], row["method"], row["condition"]


def scored_rows(episode):
    # A reference measured later can supply the missing comparison for an earlier score.
    for row in [*episode["observations"], *episode.get("comparisons", [])]:
        if (
            row.get("design")
            and not row.get("control")
            and row.get("status", "ok") == "ok"
            and row.get("total", 0) > 0
            and 0 <= row.get("hits", -1) <= row["total"]
        ):
            yield row


def learn(episodes):
    """One vote per distinct model input, not per replay or individual diffusion sample.

    This updates experiment-selection advice, never the objective or submission.
    Keep different assays and controls out of the structural reward.
    """
    groups = defaultdict(dict)
    for episode in episodes:
        for row in scored_rows(episode):
            key = (row["design"], row["method"])
            groups[key][row["condition"]] = row
    policy = []
    for (design, method), rows in sorted(groups.items()):
        feedback = [r["hits"] / r["total"] for r in rows.values()]
        # Bounded mean signed support with one neutral pseudo-observation.
        credit = round(sum(2 * f - 1 for f in feedback) / (1 + len(feedback)), 4)
        policy.append(
            dict(
                design=design,
                method=method,
                credit=credit,
                conditions=len(rows),
                misses=sum(1 for f in feedback if f < 1),
                problems=sorted({p for row in rows.values() for p in row.get("problems", [])}),
            )
        )
    return policy


def proposal(ref):
    if not ref:
        return None
    # Older entries do not bind the free-text change to a specific target.
    result = {k: ref.get(k) for k in ("focus", "next_tool", "target", "proposed_change")}
    if "conflicts" not in ref:
        result["proposed_change"] = None
    return result


def feedback(snapshot):
    """Keep measurements separate from the unverified proposal generated by the model."""
    if not snapshot["recent"]:
        return dict(episodes=0, advice=[], last=None)
    last = snapshot["recent"][-1]
    ref = last.get("reflection")
    return dict(
        episodes=len(snapshot["episode_ids"]),
        prior_decision=last.get("decision"),
        prior_reflection=proposal(ref),
        prior_follow_through=last.get("follow_through"),
        prior_diagnostics=last.get("diagnostics", []),
        example_ids=[entry["id"][:12] for entry in snapshot["recent"]],
        advice=snapshot["policy"],
        last=dict(
            id=last["id"][:12],
            status=last["status"],
            selected=last["selected"],
            observations=last["observations"],
            failures=last.get("failures", []),
        ),
    )
