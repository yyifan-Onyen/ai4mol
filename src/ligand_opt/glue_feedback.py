"""Three-arm CRBN–X–YY1 retention readout, isolated from single-target docking."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from . import experimental
from .glue_validation import prioritize
from .utils import sha256

TARGET = "CRBN Q96SW2 69-442 + YY1 P25490 1-414"
FILES = ("protocol.json", "inputs.json", "results.json", "review.json", "comparison.csv")
SETTINGS = ("candidate", "assay_id", "pairs", "time_s", "min_pct", "margin_pp", "simulated")
FIELDS = [*experimental.FIELDS[:-3], "time_s", "sample_id", "value_pct", "qc"]


def measurement_history(runs, snapshot):
    """Recheck Studio reports from this exact task before local inference.

    Only compact comparisons leave the assay archive. Exclude simulations,
    missing or changed records and failed quality controls.
    """
    from .experiment_studio import KEY, _public

    base = runs / "paired-feedback"
    if base.is_symlink() or not base.is_dir() or not snapshot["episode_ids"]:
        return []
    reports = []
    for source in base.iterdir():
        if not re.fullmatch(KEY, source.name) or source.is_symlink() or not source.is_dir():
            continue
        run = runs / ("glue_" + source.name)
        try:
            if run.is_symlink() or (run / "protocol.json").is_symlink():
                continue
            protocol = json.loads((run / "protocol.json").read_text())
            if protocol.get("scope") != snapshot["scope"]:
                continue
            screen = read_screen(run)
            result = json.loads((run / "results.json").read_text())
            if (
                not screen["adaptive"]
                or result["rounds"][-1]["episode_id"] not in snapshot["episode_ids"]
            ):
                continue
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        for folder in source.iterdir():
            if not re.fullmatch(KEY, folder.name) or folder.is_symlink():
                continue
            try:
                if any(
                    (folder / path).is_symlink()
                    for path in (
                        "plan.json",
                        "review",
                        "review/report.json",
                        "review/measurements.csv",
                        "source.bin",
                    )
                ):
                    continue
                plan = _public(folder, run)
                if plan["simulated"] is not False or plan["status"] not in {
                    "threshold_met",
                    "threshold_not_met",
                }:
                    continue
                rows = plan["comparisons"]
                reports.append(
                    dict(
                        evidence="User-reported assay, independent verification pending",
                        report_sha256=plan["report_sha256"],
                        endpoint=plan["endpoint"],
                        time_s=plan["time_s"],
                        design=plan["name"],
                        smiles=plan["compounds"][plan["candidate"]],
                        pairs=len(rows),
                        passed=sum(r["passed"] for r in rows),
                        minimum_difference_pp=min(
                            min(r["vs_apo_pp"], r["vs_lwk_pp"]) for r in rows
                        ),
                        min_pct=plan["min_pct"],
                        margin_pp=plan["margin_pp"],
                        status=plan["status"],
                        reviewed_at=plan["reviewed_at"],
                    )
                )
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
    return sorted(reports, key=lambda r: r["reviewed_at"])[-12:]


def challenge_counts(run, screen, challenge):
    """Optional matched control. Keep ligand bridges and protein proximity separate."""
    protocol = challenge["protocol"]
    lead = screen["options"][0]
    if (
        protocol["reference"] != sha256(run / "results.json")
        or protocol["reference_id"] != screen["candidate"]
        or protocol["templates"] is not False
        or protocol["pocket_constraints"] is not False
        or protocol["models_per_condition"] != 3
        or type(protocol["seed"]) is not int
        or protocol["conditions"]
        != [
            {k: lead[k] for k in ("name", "smiles", "site")},
            dict(name="LWK", smiles=screen["parent"], site=None),
            dict(name="apo", smiles=None, site=None),
        ]
    ):
        raise ValueError("Mismatched controls")
    counts = {}
    for key, name in (("x", lead["name"]), ("parent", "LWK"), ("apo", "apo")):
        rows = challenge["conditions"][name]["samples"]
        if len(rows) != 3 or len({r["sha256"] for r in rows}) != 3:
            raise ValueError("Incomplete controls")
        counts[key] = dict(zf2=sum(r["zf2_contact"] is True for r in rows))
        if key != "apo":
            counts[key]["bridges"] = sum(
                r["geometry_ok"] is True and bool(r["yy1_4A"]) for r in rows
            )
    return dict(seed=protocol["seed"], **counts)


def read_screen(run: Path, journal=None):
    if run.is_symlink() or any(
        (run / f).is_symlink() or (run / f).stat().st_size > 5_000_000 for f in FILES
    ):
        raise ValueError("Invalid screen")
    result = json.loads((run / "results.json").read_text())
    if journal is not None:
        saved = journal.export(run.name.removeprefix("glue_"))
        if (
            not saved
            or saved["run"]["kind"] != "glue"
            or saved["run"]["status"] != "completed"
            or saved["events"][-1]["event"] != "task.completed"
            or saved["events"][-1]["data"] != result
        ):
            raise ValueError("Screen record changed")
    protocol = json.loads((run / "protocol.json").read_text())
    inputs = json.loads((run / "inputs.json").read_text())
    if (
        result["status"] != "completed"
        or result["protocol"] not in {"crbn-yy1-2", "ligopt-agent-1"}
        or protocol["version"] != result["protocol"]
        or protocol["input_hash"] != sha256(run / "inputs.json")
        or {k: len(v) for k, v in inputs["sequences"].items()} != {"A": 374, "T": 414}
        or any(result["artifacts"][f] != sha256(run / f) for f in ("review.json", "comparison.csv"))
    ):
        raise ValueError("CRBN–YY1 inputs or results changed")
    rows = {r["candidate_id"]: r for r in result["candidates"]}
    adaptive = result["protocol"] == "ligopt-agent-1"
    if adaptive:
        last = result["rounds"][-1]
        priority = last["priority"]
        submission = last["actions_log"][-1]
        if (
            not priority
            or last["status"] != "completed"
            or last["candidates"] != result["candidates"]
            or submission["tool"] != "submit_candidate"
            or submission["choice"] != ",".join(priority)
            or len(set(priority)) != len(priority)
            or any(
                not re.fullmatch(r"c[0-9]{4}", key)
                or not rows[key].get("structure")
                or any(
                    (run / (key + ext)).is_symlink()
                    or sha256(run / (key + ext)) != result["artifacts"][key + ext]
                    for ext in (".cif", ".sdf")
                )
                for key in priority
            )
        ):
            raise ValueError("Inconsistent agent submission")
    else:
        priority = prioritize(result["candidates"])
    review = result["review"]
    if (
        not priority
        or review["priority"] != priority
        or review["recommended"] != priority[0]
        or review != json.loads((run / "review.json").read_text())
        or len(rows) != len(result["candidates"])
        or rows["c0000"]["name"] != "LWK"
        or rows["c0000"]["smiles"] != inputs["smiles"]
        or "c0000" in priority
    ):
        raise ValueError("No verified ternary shortlist")
    return dict(
        ternary=True,
        target="CRBN–X–YY1",
        method=result["execution"],
        simulated=False,
        candidate=priority[0],
        adaptive=adaptive,
        observations=(
            [r for trial in result["rounds"] for r in trial["observations"]]
            if adaptive and protocol.get("round_mode") in {"evaluation","research"}
            else last["observations"] if adaptive else []
        ),
        options=[rows[c] for c in priority],
        context=review["context"],
        parent=inputs["smiles"],
    )


def _plan(run, candidate, assay_id, pairs, time_s, min_pct, margin_pp, simulated, previous=None):
    if (
        not isinstance(assay_id, str)
        or not re.fullmatch(r"[\w][\w ./:-]{0,99}", assay_id)
        or type(pairs) is not int
        or not 1 <= pairs <= 1000
        or type(time_s) is not int
        or time_s <= 0
        or any(type(v) not in (int, float) or not 0 < v <= 100 for v in (min_pct, margin_pp))
        or type(simulated) is not bool
    ):
        raise ValueError("Invalid retention settings")
    screen = read_screen(run)
    lead = next((x for x in screen["options"] if x["candidate_id"] == candidate), None)
    if not lead or not lead["smiles"] or lead["smiles"] == screen["parent"]:
        raise ValueError("Select X from the ternary shortlist")
    return dict(
        format="ligopt-ternary-1",
        run=str(run.resolve()),
        hashes={name: sha256(run / name) for name in FILES},
        target=TARGET,
        candidate=candidate,
        name=lead["name"],
        assay_id=assay_id,
        endpoint="CRBN_YY1_retained_complex_pct_common_reference",
        compounds={"apo": "", "c0000": screen["parent"], candidate: lead["smiles"]},
        pairs=pairs,
        time_s=time_s,
        min_pct=min_pct,
        margin_pp=margin_pp,
        simulated=simulated,
        previous=previous,
        rule="At time_s in every matched set, X >= min_pct and X - max(apo, LWK) >= margin_pp. Use the same reference for all arms.",
    )


def prepare(run, folder, settings, *, previous=None):
    plan = _plan(run, **settings, previous=previous)
    return experimental.write_plan(folder, plan, FIELDS)


def decision(run, plan, digest, raw, source):
    if plan != _plan(run, **{k: plan[k] for k in SETTINGS}, previous=plan["previous"]):
        raise ValueError("Plan or originating run changed")
    report, values = experimental.checked_report(raw, plan, digest, source, FIELDS)
    report["comparisons"] = []
    report["next_candidate"] = None
    if not report["failed_samples"]:
        for n in range(1, plan["pairs"] + 1):
            apo, lwk, x = (values[str(n), k] for k in ("apo", "c0000", plan["candidate"]))
            passed = x >= Fraction(str(plan["min_pct"])) and x - max(apo, lwk) >= Fraction(
                str(plan["margin_pp"])
            )
            report["comparisons"].append(
                dict(
                    pair=n,
                    value_pct=float(x),
                    vs_apo_pp=float(x - apo),
                    vs_lwk_pp=float(x - lwk),
                    passed=passed,
                )
            )
        passed = all(r["passed"] for r in report["comparisons"])
        report["status"] = "threshold_met" if passed else "threshold_not_met"
        # Repeat a hit or try the next shortlisted molecule under the same criteria.
        ids = [x["candidate_id"] for x in read_screen(run)["options"]]
        index = ids.index(plan["candidate"]) + (0 if passed else 1)
        if index < len(ids):
            report["next_candidate"] = ids[index]
    # The assay concerns two proteins. It cannot produce a single-target docking task.
    return report, None
