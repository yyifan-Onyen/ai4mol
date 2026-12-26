"""Verify a portable release before using its validation-selected policy in another run."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter

from .edit_policy import validate_policy
from .rsi_results import selection_history
from .rsi_study import aggregate


def selected_policy(protocol, decision, validation, policies):
    """Recompute the gate using validation data only. Never choose from the holdout table."""
    arms = protocol["arms"]
    selected = decision["selected"]
    if (
        protocol["format"] != "rsi-paired-study-2"
        or type(protocol["waves"]) is not int
        or not 2 <= protocol["waves"] <= 18
        or arms != list(range(protocol["waves"] + 3))
        or len(policies) != len(arms)
        or type(selected) is not int
        or selected not in arms
        or decision["policy_hashes"] != [p["sha256"] for p in policies]
        or decision["policy"] != policies[selected]["sha256"]
    ):
        raise ValueError("Wrong policy at validation gate")
    groups = {}
    tasks = None
    for version, policy in enumerate(policies):
        rows = [r for r in validation["rows"] if r["version"] == version]
        ids = {r["task_id"]: r["target"] for r in rows}
        if tasks is None:
            tasks = ids
        if (
            not rows
            or len(rows) != len(ids)
            or ids != tasks
            or policy["generation"] != version
            or policy["split"] != protocol["split_sha256"]
            or policy["previous"] != (policies[version - 1]["sha256"] if version else None)
            or any(
                r["split"] != "validation"
                or r["dataset"] != "molgenbench"
                or r["policy"] != policy["sha256"]
                for r in rows
            )
            or aggregate(rows) != validation["totals"][str(version)]["molgenbench"]
        ):
            raise ValueError("Validation cohort, policy or scores changed")
        groups[f"v{version}"] = aggregate(rows)
    if len(validation["rows"]) != len(arms) * len(tasks):
        raise ValueError("Unexpected validation rows")
    selection_history(groups, decision, arms)
    return policies[selected]


def release_policy(folder):
    """Read known records only. An archive is data, never executable code."""

    def file(name, limit=1_000_000):
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            raise ValueError(f"Missing or invalid release file {name}")
        return path.read_bytes()

    def checksum(data):
        return hashlib.sha256(data).hexdigest()

    try:
        manifest = json.loads(file("manifest.json"))
        meta = file("studio.json")
        if checksum(meta) != manifest["studio.json"]:
            raise ValueError("Changed release index")
        metadata = json.loads(meta)
        if metadata["format"] != "ligopt-rsi-report-1":
            raise ValueError("Unsupported release")
        raw = file("policy.json")
        bundle = file("traces.zip", 64_000_000)
        for name, data in [("policy.json", raw), ("traces.zip", bundle)]:
            if manifest[name] != checksum(data) or manifest[name] != metadata["downloads"][name]:
                raise ValueError("Mismatched policy or trace archive")

        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            names = Counter(archive.namelist())

            def record(name, bound=True):
                entry = "rolling/" + name
                if names[entry] != 1 or archive.getinfo(entry).file_size > 12_000_000:
                    raise ValueError("Missing or ambiguous validation record")
                payload = archive.read(entry)
                if bound and metadata["bindings"][name] != checksum(payload):
                    raise ValueError("Changed validation record")
                return json.loads(payload)

            protocol = record("protocol.json")
            decision = record("selection.json")
            validation = record("validation.json")
            if (
                decision["validation_sha256"] != metadata["bindings"]["validation.json"]
                or not 1 <= len(protocol["arms"]) <= 21
            ):
                raise ValueError("Stale validation decision")
            policies = [
                validate_policy(record(f"policies/v{i}.json", False))
                for i in range(len(protocol["arms"]))
            ]
        chosen = selected_policy(protocol, decision, validation, policies)
        if validate_policy(json.loads(raw)) != chosen:
            raise ValueError("Published policy differs from the validated choice")
        return chosen
    except (KeyError, TypeError, IndexError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ValueError("Invalid RSI release") from exc
