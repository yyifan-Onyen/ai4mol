"""Portable, offline consistency check of an extracted LigOpt RSI delivery. Python 3.10+ only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def require(ok, context):
    if not ok:
        raise ValueError(f"Failed artifact check: {context}")


def read(path):
    return json.loads(path.read_bytes())


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def digest(obj):
    return sha(
        json.dumps(
            obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def inventory(root):
    checksum = root / "SHA256SUMS.txt"
    require(checksum.is_file() and not checksum.is_symlink(), "missing checksum list")
    expected = {}
    for line in checksum.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        require(match and match[2] not in expected, "malformed or duplicate checksum")
        expected[match[2]] = match[1]
    require(expected, "empty inventory")
    remaining = set(expected)
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symbolic link in archive")
        if not path.is_file() or path == checksum:
            continue
        key = path.relative_to(root).as_posix()
        if key in expected:
            remaining.remove(key)
            require(sha(path.read_bytes()) == expected[key], key)
    require(not remaining, "missing inventory entries")
    return len(expected)


def real_run(folder):
    meta = read(folder / "codex_metadata.json")
    usage = read(folder / "summary.json")
    calls = [json.loads(line) for line in (folder / "tool_calls.jsonl").read_bytes().splitlines()]
    turns = [json.loads(line) for line in (folder / "model_turns.jsonl").read_bytes().splitlines()]
    tokens = usage["api_usage"]
    require(
        meta["base_url"] == "https://api.openai.com/v1"
        and meta["model"] == "gpt-5.4-nano"
        and not meta["shell_enabled"]
        and usage["status"] == "completed"
        and usage["tool_errors"] == 0,
        "unexpected endpoint, model or completion status",
    )
    require(
        len(turns) == len(calls) == tokens["requests"] == tokens["turns"]
        and len({t["response_id"] for t in turns}) == len(turns)
        and tokens["rejected_calls"] == 0,
        "model action accounting",
    )
    for i, (turn, call) in enumerate(zip(turns, calls, strict=True), 1):
        require(
            turn["turn"] == i == turn["tool_index"] == call["index"]
            and turn["status"] == "returned"
            and turn["tool"] == call["tool"]
            and call["tool"] in turn["offered"]
            and turn["model"] == tokens["resolved_model"]
            and turn["mcp_arguments_sha256"] == digest(call["arguments"]),
            f"model-to-tool binding {i}",
        )
    require(
        [c["tool"] for c in calls[-3:]]
        == ["inspect_contact_evidence", "check_candidate_assay", "submit_candidate"]
        and all(
            c["arguments"]["candidate_id"] == usage["selected_candidate_id"] for c in calls[-3:]
        ),
        "final checks must precede submission of the checked structure",
    )
    for k in ("input_tokens", "output_tokens", "cached_input_tokens"):
        require(sum(t[k] for t in turns) == tokens[k], k)
    return dict(
        id=usage["selected_candidate_id"],
        calls=len(calls),
        input=tokens["input_tokens"],
        output=tokens["output_tokens"],
    )


def events(folder):
    journal = read(folder / "studio-events.json")
    previous = None
    run = journal["run"]
    for i, record in enumerate(journal["events"], 1):
        raw = dict(record)
        saved = raw.pop("sha256")
        require(
            raw["seq"] == i
            and raw["previous"] == previous
            and raw["run_id"] == run["id"]
            and saved == digest(raw),
            f"event {i}",
        )
        previous = saved
    require(
        previous == run["last_hash"]
        and run["status"] == "completed"
        and run["last_seq"] == len(journal["events"]),
        "last event",
    )
    return dict(id=run["id"], events=run["last_seq"], last_hash=previous)


def review(z, base, seal):
    """Reconstruct the actual search and review settings, including unsuccessful comparisons."""
    row = seal["row"]

    def fetch(name):
        raw = z.read(base + name)
        require(sha(raw) == seal["files"][name], base + name)
        return json.loads(raw)

    spec = fetch("protocol.json")
    task = spec["task"]
    effort = task["docking"]["exhaustiveness"]
    require(
        spec["method"] == "rsi"
        and task["min_improvement"] == 0.5
        and spec["seed"] == 2026
        and type(effort) is int
        and effort in (2, 4)
        and task["task_id"] == row["task_id"],
        "frozen search settings",
    )
    if row["split"] == "experience":
        require(not spec.get("review_plan") and not row["trials"], "unexpected training review")
        return effort, 0
    require(
        spec["review_plan"]
        == dict(
            rule="three-paired-seeds-v1",
            seeds=[2027, 2028, 2029],
            exhaustiveness=effort,
            max_dockings=6,
        ),
        "frozen review settings",
    )
    if row["status"] != "completed":
        require(not row["passed"], "failed search marked as successful")
        return effort, 0
    summary = fetch("summary.json")
    trace = fetch("review/review.json")
    thresholds = task["min_improvement"]
    require(
        trace["protocol_sha256"] == seal["files"]["protocol.json"]
        and trace["summary_sha256"] == seal["files"]["summary.json"]
        and trace["status"] == "completed"
        and summary["selected_candidate_id"] == row["selected"]
        and summary["best_smiles"] == row["selected_smiles"]
        and summary["computational_success"] is row["search_pass"]
        and round(summary["improvement_kcal_mol"], 6) == row["search_delta"]
        and len(trace["trials"]) == 3
        and row["review_cost"] == trace["docking_calls"],
        "selection and review mismatch",
    )
    values = []
    for i, h in enumerate(trace["trials"], 1):
        name = f"review/trial_{i}/review.json"
        trial = fetch(name)
        who = trial["selected_candidate_id"]
        result = trial["results"]
        require(
            h == seal["files"][name]
            and trial["summary_sha256"] == trace["summary_sha256"]
            and trial["baseline_candidate_id"] == "c0000"
            and who == row["selected"]
            and set(result) == {"c0000", who}
            and trial["seed"] == 2026 + i
            and trial["exhaustiveness"] == effort
            and trial["status"] == "completed",
            "wrong paired worker",
        )
        delta = result["c0000"]["score"] - result[who]["score"]
        require(
            delta == trial["assay"]["improvement_kcal_mol"]
            and trial["assay"]["required_improvement_kcal_mol"] == thresholds
            and trial["assay"]["passes_computational_assay"] is (delta >= thresholds),
            "wrong pair decision",
        )
        values.append(delta)
    require(
        [round(v, 6) for v in values] == row["trials"]
        and row["review_pass"] is (min(values) >= thresholds)
        and row["passed"] is (row["review_pass"] and row["search_pass"]),
        "wrong combined outcome",
    )
    return effort, len(values)


def trials(folder):
    table = defaultdict(list)
    with (folder / "tool_calls.csv").open(encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            table[row["key"]].append(row)
    total = pairs = 0
    efforts = set()
    with zipfile.ZipFile(folder / "traces.zip") as z:
        names = set(z.namelist())
        require(len(names) == len(z.namelist()) and z.testzip() is None, "damaged archive")
        seals = {name.split("/")[1] for name in names if re.fullmatch("runs/[^/]+/seal.json", name)}
        require(seals and table.keys() <= seals, "unbound trials")
        exported = defaultdict(set)
        for name in names:
            if name.startswith("runs/"):
                _, code, member = name.split("/", 2)
                require(
                    code in seals and member and ".." not in member.split("/"),
                    "unbound trace member",
                )
                if member != "seal.json":
                    exported[code].add(member)
        for key in sorted(seals):
            base = f"runs/{key}/"
            seal = json.loads(z.read(base + "seal.json"))
            require(seal["sha256"] == digest([seal["row"], seal["files"]]), key)
            for member in exported[key]:
                require(sha(z.read(base + member)) == seal["files"].get(member), base + member)
            effort, n = review(z, base, seal)
            efforts.add(effort)
            pairs += n
            path = base + "tool_calls.jsonl"
            if path not in names:
                require(not table[key] and seal["row"]["calls"] == 0, key)
                continue
            raw = z.read(path)
            expected = sha(raw)
            require(expected == seal["files"]["tool_calls.jsonl"], key)
            lines = raw.splitlines()
            require(len(lines) == len(table[key]) == seal["row"]["calls"], key)
            for i, (line, record) in enumerate(zip(lines, table[key], strict=True), 1):
                call = json.loads(line)
                require(
                    int(record["index"]) == call["index"] == i
                    and record["tool"] == call["tool"]
                    and expected == record["tool_sha256"]
                    and digest(call["arguments"]) == record["arguments_sha256"]
                    and digest(call["result"]) == record["result_sha256"],
                    f"{key} action {i}",
                )
            total += len(lines)
    info = read(folder / "analysis.json")
    metrics = info.get("totals") if "comparisons" in info and "totals" in info else None
    if metrics:
        require(metrics["tasks"] == len(seals) and metrics["calls"] == total, "stream totals")
    else:
        stats = info["usage"]
        require(stats["runs"] == len(seals) and stats["tools"] == total, "study totals")
    require(len(efforts) == 1, "inconsistent search effort")
    (effort,) = efforts
    require(info.get("protocol", {}).get("exhaustiveness", effort) == effort, "effort metadata")
    return dict(runs=len(seals), calls=total, review_pairs=pairs, exhaustiveness=effort)


def decision(folder):
    result = read(folder / "analysis.json")
    with zipfile.ZipFile(folder / "traces.zip") as z:
        lock = z.read("lock.json")
        require(sha(lock) == result["lock"], "submission lock")
        frozen = json.loads(lock)
        for file, expected in frozen["inputs"].items():
            require(sha(z.read(file)) == expected, file)
    by_id = defaultdict(dict)
    for r in result["measures"]:
        if r["score"] is not None:
            require(r["baseline"] - r["score"] == r["gain"], "paired gain")
        require(r["stage"] not in by_id[r["cid"]], "repeated stage")
        by_id[r["cid"]][r["stage"]] = r["gain"]
    for k, row in result["summary"].items():
        cid = row["selected"]
        require(frozen[k]["selected"] == cid, "selection changed after lock")
        if cid != "c0000":
            roles = ["trial1", "trial2", "trial3", "effort4", "fresh1", "fresh2", "fresh3"]
            gains = [by_id[cid][r] for r in roles]
            require(
                min(by_id[cid][r] for r in ["primary", "second"]) >= 0.5
                and gains == row["confirmation_gains"]
                and row["confirmed"] == all(v is not None and v >= 0.5 for v in gains),
                k,
            )
    return dict(
        unique=len(by_id) - 1, measurements=len(result["measures"]), selected=result["selected_ids"]
    )


def stability(folder, lineage):
    """Bind every fresh paired outcome to a locked ID, its protocol and both workers."""
    spec = read(folder / "protocol.json")
    results = read(folder / "results.json")
    data = read(folder / "analysis.json")
    lock = lineage["lock"]
    seeds = [
        1_000_000 + int(digest(["abl1-after-lock-v1", lock, i])[:12], 16) % 100_000_000
        for i in range(16)
    ]
    cids = set(lineage["selected_ids"]) - {"c0000"}
    require(
        data["format"] == "ligopt-abl1-stability-report-1"
        and data["lock"] == spec["source"]["lock.json"] == lock
        and spec["seeds"] == data["seeds"] == seeds
        and len(set(seeds)) == 16
        and spec["efforts"] == data["efforts"] == [2, 4, 8]
        and spec["primary_effort"] == data["primary"] == 4
        and spec["task"]["min_improvement"] == 0.5
        and data["api_requests"] == results["api_requests"] == 0
        and spec["arms"] == {arm: x["selected"] for arm, x in lineage["summary"].items()}
        and set(spec["members"]) == cids | {"c0000"}
        and set(data["candidates"]) == cids
        and set(data["summary"]) == cids
        and data["summary"] == results["summary"]
        and data["protocol"] == results["protocol"] == sha((folder / "protocol.json").read_bytes())
        and data["source"] == sha((folder / "results.json").read_bytes())
        and results["workers"] == sha((folder / "workers.json").read_bytes())
        and all(
            sha((folder / k).read_bytes()) == results["artifacts"][k]
            for k in ["paired.csv", "poses.sdf"]
        ),
        "sensitivity protocol and files",
    )
    workers = read(folder / "workers.json")
    by_key = {(r["cid"], r["seed"], r["effort"]): r for r in workers}
    require(
        len(workers)
        == len(by_key)
        == results["n"]
        == spec["expected"]
        == data["expected"]
        == (len(cids) + 1) * 48
        and data["failed"] == results["failed"] == sum(r["score"] is None for r in workers)
        and len({r["receipt"]["key"] for r in workers}) == len(workers),
        "sensitivity workers",
    )
    with (folder / "paired.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    require(
        len(pairs) == len(data["rows"]) == results["comparisons"] == len(cids) * 48,
        "sensitivity pairs",
    )
    groups = defaultdict(dict)
    for raw, row in zip(pairs, data["rows"], strict=True):
        cid, seed, effort = row["cid"], row["seed"], row["effort"]
        require(
            raw == {k: "" if v is None else str(v) for k, v in row.items()}
            and cid in cids
            and seed in seeds
            and effort in data["efforts"]
            and seed not in groups[cid, effort],
            "sensitivity CSV",
        )
        for label, who, score in [("candidate", cid, "score"), ("baseline", "c0000", "baseline")]:
            w = by_key[who, seed, effort]
            require(
                w["score"] == row[score]
                and w["vina_seed"] == row["vina_seed"] == seed + 1
                and w["receipt"]["key"] == row[label + "_key"]
                and w["receipt"]["candidate"] == who
                and w["receipt"]["stage"] == f"seed{seed}_effort{effort}",
                "paired worker",
            )
        gain = None if None in (row["baseline"], row["score"]) else row["baseline"] - row["score"]
        require(
            gain == row["gain"] and row["passed"] is (gain is not None and gain >= 0.5),
            "sensitivity gain",
        )
        groups[cid, effort][seed] = row
    for cid in cids:
        item = data["candidates"][cid]
        arms = [k for k, v in spec["arms"].items() if v == cid]
        require(
            item["smiles"] == spec["members"][cid]
            and set(item["arms"]) == set(arms)
            and all(
                item["checks"] == lineage["summary"][k]["confirmation_gains"]
                and item["confirmed"] == lineage["summary"][k]["confirmed"]
                for k in arms
            )
            and item["sha256"] == sha((folder / (cid + ".sdf")).read_bytes()),
            "unmodified submission",
        )
        for effort in data["efforts"]:
            group = groups[cid, effort]
            valid = [r for r in group.values() if r["gain"] is not None]
            values = [r["gain"] for r in valid]
            require(
                group.keys() == set(seeds)
                and data["summary"][cid][str(effort)]
                == dict(
                    total=len(seeds),
                    valid=len(valid),
                    missing=len(seeds) - len(valid),
                    median=median(values) if valid else None,
                    worst=min(values, default=None),
                    best=max(values, default=None),
                    passed=sum(r["passed"] for r in valid),
                    baseline_near=sum(r["baseline_rmsd_A"] <= 2 for r in valid),
                    candidate_near=sum(r["candidate_rmsd_A"] <= 2 for r in valid),
                    both_near=sum(
                        max(r["baseline_rmsd_A"], r["candidate_rmsd_A"]) <= 2 for r in valid
                    ),
                ),
                "sensitivity statistics",
            )
    return dict(
        workers=len(workers),
        pairs=len(pairs),
        primary={c: data["summary"][c]["4"]["passed"] for c in sorted(cids)},
    )


ARMS = ("cold", "first", "fixed", "rolling")


def normalized_task(spec, effort):
    """Exclude only the tested parameter. Keep all budgets, constraints and scorer options."""
    task = spec["task"]
    dock = dict(task["docking"])
    require(dock.pop("exhaustiveness") == effort, "trial search effort")
    return digest(dict(task, docking=dock))


def read_report(folder, effort, *, panel):
    checks = read(folder / "manifest.json")
    required = {
        "index.html",
        "analysis.json",
        "report.pdf",
        "comparisons.csv",
        "executions.csv",
        "review.csv",
        "submitted.sdf",
        "tool_calls.csv",
        "traces.zip",
    }
    require(
        set(checks) == required
        and all(
            not (folder / name).is_symlink() and sha((folder / name).read_bytes()) == checks[name]
            for name in sorted(required)
        ),
        "report manifest",
    )
    counts = trials(folder)
    info = read(folder / "analysis.json")
    spec = info["protocol"]
    require(
        counts["exhaustiveness"] == effort
        and spec["format"] == ("ligopt-unseen-1" if panel else "ligopt-stream-1")
        and spec["seed"] == 2026
        and spec["paired_seeds"] == [2027, 2028, 2029]
        and spec["minimum"] == 0.5
        and counts["runs"] == (132 if panel else 270)
        and not info["totals"]["api_requests"],
        "unexpected trial design",
    )
    seen, bykey = {}, {}
    with zipfile.ZipFile(folder / "traces.zip") as z:
        require(
            sha(z.read("inputs.json")) == spec["split"]
            and json.loads(z.read("protocol.json")) == spec,
            "report input binding",
        )
        raw = json.loads(z.read("inputs.json"))
        records = raw["entries"]
        ids = {r["task_id"] for r in records}
        require(len(records) == len(ids) == (33 if panel else 108), "input count")
        inputs = {
            r["task_id"]: {k: v for k, v in r.items() if k not in ("task_sha256", "path")}
            for r in records
        }
        locks = (
            {5: spec["policies"]}
            if panel
            else {w: json.loads(z.read(f"before-probe-{w}.json"))["policies"] for w in (2, 3, 4)}
        )
        for name in sorted(
            n for n in z.namelist() if n.startswith("runs/") and n.endswith("/seal.json")
        ):
            key = name.split("/")[1]
            row = json.loads(z.read(name))["row"]
            protocol = json.loads(z.read(f"runs/{key}/protocol.json"))
            task = row["task_id"]
            require(
                task in inputs
                and protocol["source_sha256"] == spec["engine"]
                and inputs[task]["target"] == row["target"]
                and row["wave"] == inputs[task]["wave"]
                and inputs[task]["split"] == row["split"],
                "run identity",
            )
            signature = normalized_task(protocol, effort)
            require(seen.setdefault(task, signature) == signature, "changed task across policies")
            if row["split"] == "probe":
                bykey[key] = row
    require(set(seen) == ids, "coverage of every source structure")
    assignments = {}
    for item in info["rows"]:
        arm, code, task = item["arm"], item["key"], item["task_id"]
        require(
            arm in ARMS
            and (arm, task) not in assignments
            and code in bykey
            and item["policy"] == locks[item["wave"]][arm]
            and all(item[k] == v for k, v in bykey[code].items()),
            "assignment to the locked policy",
        )
        assignments[arm, task] = item
    require(
        set(assignments)
        == {(k, t) for k in ARMS for t, i in inputs.items() if i["split"] == "probe"}
        and set(bykey) == {r["key"] for r in assignments.values()},
        "paired roster",
    )
    return dict(
        engine=spec["engine"],
        inputs=inputs,
        signatures=seen,
        rows=assignments,
        lock=locks[5 if panel else 4],
        counts=counts,
        split=spec["split"],
        manifest=sha((folder / "manifest.json").read_bytes()),
        protocol=spec,
    )


def assert_matched(low, high):
    for key in ("engine", "inputs", "signatures"):
        require(low[key] == high[key], "mismatch in " + key)
    require(set(low["rows"]) == set(high["rows"]), "cross-effort assignments")


def ensure_disjoint(stream, panel):
    require(
        stream["lock"] == panel["lock"] and stream["engine"] == panel["engine"], "panel model lock"
    )
    for key in (
        "target",
        "receptor_sha256",
        "initial_smiles",
        "task_id",
        "cluster",
        "murcko",
        "source_key",
        "line",
    ):
        require(
            not (
                {r[key] for r in stream["inputs"].values()}
                & {r[key] for r in panel["inputs"].values()}
            ),
            "panel overlaps the stream on " + key,
        )


def csv_bytes(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def comparison_tables(sets, paired):
    """No pooling across the two settings. Original wave 2 remains descriptive."""
    table = []
    for panel in (False, True):
        lo, hi = [sets[e, panel] for e in (2, 4)]
        assert_matched(lo, hi)
        for (arm, t), low in sorted(lo["rows"].items()):
            high = hi["rows"][arm, t]
            item = dict(
                group="holdout" if panel else "wave2" if low["wave"] == 2 else "primary",
                target=low["target"],
                wave=low["wave"],
                task_id=t,
                arm=arm,
                initial_smiles=low["initial_smiles"],
            )
            for k, v in [("2", low), ("4", high)]:
                for field in (
                    "key",
                    "selected_smiles",
                    "policy",
                    "search_delta",
                    "worst",
                    "passed",
                    "tool_sha256",
                    "status",
                ):
                    item[f"{field}_{k}"] = v.get(field)
            table.append(item)
    contrasts = {}
    target_rows = []
    for label, phases, panel, n in [
        ("primary", {3, 4}, False, 36),
        ("holdout", {5}, True, 33),
        ("wave2", {2}, False, 18),
    ]:

        def subset(e, k):
            return sorted(
                [
                    r
                    for (a, _), r in sets[e, panel]["rows"].items()
                    if a == k and r["wave"] in phases
                ],
                key=lambda r: r["task_id"],
            )

        cross = {}
        byeffort = {}
        for e in [2, 4]:
            rows = {k: subset(e, k) for k in ARMS}
            require(all(len(v) == n for v in rows.values()), "unbalanced cohort")
            byeffort[str(e)] = dict(
                passes={k: sum(r["passed"] for r in v) for k, v in rows.items()},
                rolling_vs_fixed=paired(rows["rolling"], rows["fixed"]),
            )
            targets = sorted(set(r["target"] for r in rows["cold"]))
            for t in targets:
                sub = {k: [r for r in v if r["target"] == t] for k, v in rows.items()}
                require(all(len(v) == 3 for v in sub.values()), "unequal probes per target")
                target_rows.append(
                    dict(
                        group=label,
                        effort=e,
                        target=t,
                        tasks=3,
                        **{k: sum(r["passed"] for r in v) for k, v in sub.items()},
                    )
                )
        for arm in ARMS:
            cross[arm] = paired(subset(4, arm), subset(2, arm))
        contrasts[label] = dict(tasks=n, efforts=byeffort, high_vs_low=cross)
    require(
        Counter(r["group"] for r in table) == dict(primary=144, holdout=132, wave2=72),
        "comparison count",
    )
    return table, target_rows, contrasts


def pair_counts(rows, comparison):
    """Independently recompute point estimates. The project audit also repeats the bootstrap."""
    grouped = defaultdict(list)
    require(
        rows and len({(r["target"], r["task_id"]) for r in rows}) == len(rows),
        "empty or repeated pair",
    )
    counts = Counter(wins=0, losses=0, both=0, neither=0, changed=0)
    for a, b in zip(rows, comparison, strict=True):
        require((a["task_id"], a["target"]) == (b["task_id"], b["target"]), "mispaired target")
        left, right = a["passed"], b["passed"]
        require(type(left) is bool and type(right) is bool, "invalid pass field")
        counts[
            "both" if left and right else "wins" if left else "losses" if right else "neither"
        ] += 1
        counts["changed"] += int(a.get("selected_smiles") != b.get("selected_smiles"))
        grouped[a["target"]].append(int(left) - int(right))
    return dict(
        tasks=len(rows),
        targets=len(grouped),
        **counts,
        difference=round(sum(sum(v) / len(v) for v in grouped.values()) / len(grouped), 8),
    )


def compare_efforts(root, overview):
    """Bind the four reports, wave locks, input partition and paired CSVs to sealed executions."""
    location = root / "effort2"
    plan = read(location / "protocol.json")
    out = read(location / "results.json")
    require(
        plan["format"] == "rsi-effort-study-1"
        and plan["api_requests"] == 0
        and out["format"] == "ligopt-effort-comparison-1"
        and overview["matched"] == out,
        "comparison version",
    )
    sets = {}
    parts = {}
    for e in (2, 4):
        for panel in (False, True):
            name = "holdout" if panel else "stream"
            key = ("effort2/" if e == 2 else "") + name
            info = read_report(root / key, e, panel=panel)
            source = out["sources"][name + str(e)]
            require(
                source == {k: info[k] for k in ("manifest", "split", "engine", "counts", "lock")},
                "unbound comparison source",
            )
            expected = plan["inputs"]["validation" if panel else "series"]
            require(
                info["engine"] == plan["engine"]
                and len(info["inputs"]) == expected["count"]
                and info["split"] == expected["replicate" if e == 2 else "reference"],
                "frozen comparison input",
            )
            if not panel:
                with zipfile.ZipFile(root / key / "traces.zip") as z:
                    if e == 2:
                        require(sha(z.read("protocol.json")) == plan["plan"], "precommitted plan")
                    else:
                        require(
                            out["original_description_mismatch"]
                            == ("effort-2" in info["protocol"]["objective"]),
                            "original effort note",
                        )
            sets[e, panel] = info
            parts[key] = info["counts"]
        ensure_disjoint(sets[e, False], sets[e, True])
    tab, targets, contrasts = comparison_tables(sets, pair_counts)
    for name, data in (("matched.csv", tab), ("targets.csv", targets)):
        raw = (location / name).read_bytes()
        require(sha(raw) == out["artifacts"][name] and raw == csv_bytes(data), "unmatched " + name)
    for label, res in contrasts.items():
        ref = out["contrasts"][label]
        require(ref["tasks"] == res["tasks"], "different cohort size")
        for e, block in res["efforts"].items():
            original = ref["efforts"][e]
            require(
                original["passes"] == block["passes"]
                and all(
                    original["rolling_vs_fixed"][k] == v
                    for k, v in block["rolling_vs_fixed"].items()
                ),
                "paired arm counts",
            )
            if label != "wave2":
                section = overview if e == "4" else overview["effort2"]
                d = section["stream" if label == "primary" else "unseen"]
                require(
                    {k: v["passed"] for k, v in d["primary"].items()} == block["passes"]
                    and d["paired"]["fixed"] == original["rolling_vs_fixed"],
                    "overview comparison",
                )
        for arm, metrics in res["high_vs_low"].items():
            require(
                all(ref["high_vs_low"][arm][k] == v for k, v in metrics.items()),
                "paired effort counts",
            )
    return parts, dict(
        inputs=sum(len(v["inputs"]) for (e, _), v in sets.items() if e == 4),
        assignments=len(tab),
        target_rows=len(targets),
    )


def check_replay(folder, proof):
    calls = (folder / "tool_calls.jsonl").read_bytes()
    actions = [json.loads(line)["tool"] for line in calls.splitlines()]
    require(
        proof["input_sha256"] == proof["replay_sha256"] == sha(calls)
        and proof["original_turns_sha256"] == sha((folder / "model_turns.jsonl").read_bytes())
        and proof["tools"] == proof["original_turns_checked"] == len(actions)
        and proof["actions"] == actions
        and proof["api_requests_sent"] == proof["new_dockings"] == 0
        and proof["submitted"] == read(folder / "summary.json")["selected_candidate_id"],
        "inconsistent recorded SDK replay",
    )
    return len(actions)


def replay_checks(root):
    checks = root / "checks"
    n = sum(
        check_replay(root / "nano" / folder, read(checks / "live/replay" / f"{label}.json"))
        for label, folder in [("abl1", "abl1"), ("glue", "glue/panel")]
    )
    sdk = [read(p) for p in (checks / "sdk").glob("*.json")]
    require(
        len(sdk) == 14
        and all(
            r["input_sha256"] == r["replay_sha256"]
            and not r["api_requests_sent"]
            and not r["new_dockings"]
            and len(r["actions"]) == r["tools"]
            for r in sdk
        ),
        "SDK regression",
    )
    eq = read(checks / "postguard/equivalence.json")
    totals = eq["counts"]
    require(
        eq["api_requests"] == eq["dockings"] == 0
        and eq["manifests"]
        == [sha((checks / k / "release/manifest.json").read_bytes()) for k in ("mini", "postguard")]
        and eq["current"] == read(checks / "tests.json")["source_sha256"]
        and len(eq["calls"])
        == totals["cycle_logs"] + totals["abl1_logs"]
        == totals["identical_submitted_poses"]
        and sum(r["actions"] for r in eq["calls"].values())
        == totals["cycle_tools"] + totals["abl1_tools"],
        "cross-version replay",
    )
    return dict(
        recorded=n,
        local_sdk=sum(r["tools"] for r in sdk),
        cycle=totals["cycle_tools"] + totals["abl1_tools"],
    )


def worker_output(archive, receipt, expected):
    stage, cid = receipt["stage"], receipt["candidate"]
    base = stage + "/" + cid + "/"
    req = archive.read(base + "request.json")
    output = archive.read(base + "docking.json")
    job, record = json.loads(req), json.loads(output)
    require(
        json.loads(archive.read(f"receipts/{stage}/{cid}.json")) == receipt
        and sha(req) == receipt["request_sha256"]
        and sha(output) == receipt["result_sha256"]
        and job["seed"] == expected["seed"] + 1 == expected["vina_seed"]
        and job["task"]["docking"]["exhaustiveness"] == expected["effort"]
        and job["task"]["docking"]["scoring_function"] == record["scoring_function"] == "vina"
        and job["smiles"] == expected["smiles"]
        and record["score"] == expected["score"]
        and record["status"] == receipt["status"] == "ok"
        and archive.read(base + "input.sdf")
        and archive.read(base + "poses.sdf"),
        "unmatched worker " + base,
    )
    best = archive.read(base + "best.sdf")
    require(
        best and ("pose_sha256" not in expected or sha(best) == expected["pose_sha256"]),
        "worker pose " + base,
    )


def worker_checks(folder):
    """Read the frozen worker requests and outputs, including the two cached parents."""
    genetic, stability_dir = folder / "lineages", folder / "stability"
    with zipfile.ZipFile(genetic / "traces.zip") as trace:
        protocol = json.loads(trace.read("protocol.json"))
        receipts = json.loads(trace.read("workers.json"))
    info = read(genetic / "analysis.json")
    measures = {(r["stage"], r["cid"]): r for r in info["measures"]}
    smiles = {r["cid"]: r["smiles"] for r in info["rows"]}
    smiles["c0000"] = protocol["task"]["initial_ligand"]["smiles"]
    unique = set()
    with zipfile.ZipFile(genetic / "computations.zip") as archive:
        require(
            len(archive.namelist()) == 6 * len(receipts) and len(measures) == len(receipts),
            "lineage worker count",
        )
        for receipt in receipts:
            stage, cid = key = (receipt["stage"], receipt["candidate"])
            row = measures[key]
            require(
                key not in unique
                and [row["seed"], row["exhaustiveness"]] == protocol["stages"][stage]
                and row["baseline"] == measures[stage, "c0000"]["score"]
                and all(
                    row[f] == receipt[f]
                    for f in ("key", "cache_hit", "request_sha256", "result_sha256")
                ),
                "lineage worker identity",
            )
            unique.add(key)
            worker_output(
                archive, receipt, dict(row, smiles=smiles[cid], effort=row["exhaustiveness"])
            )
    panel = read(stability_dir / "protocol.json")
    records = read(stability_dir / "workers.json")
    with zipfile.ZipFile(stability_dir / "computations.zip") as archive:
        require(len(archive.namelist()) == 6 * len(records), "sensitivity worker count")
        for row in records:
            cid = row["cid"]
            require(smiles[cid] == panel["members"][cid], "candidate changed")
            worker_output(archive, row["receipt"], dict(row, smiles=smiles[cid]))
    return dict(lineages=len(unique), sensitivity=len(records))


def graph_records(root):
    """Verify the provenance of the RDKit audit without requiring RDKit on the reader's machine."""
    study = root / "chemistry"
    info = read(study / "audit.json")
    sources = {
        "abl1_nano": "nano/abl1/candidates.sdf",
        "glue_nano": "nano/glue/candidates.sdf",
        "abl1_refine": "abl1/refine/new_children.sdf",
        "abl1_lineages": "abl1/lineages/children.sdf",
    }
    require(
        info["format"] == "ligopt-graph-replay-1"
        and info["api_requests"] == info["docking_calls"] == 0,
        "graph audit version",
    )
    tables = {}
    for name in ("edits", "structures"):
        path = study / (name + ".csv")
        require(sha(path.read_bytes()) == info["artifacts"][path.name], path.name)
        with path.open(encoding="utf-8", newline="") as stream:
            tables[name] = list(csv.DictReader(stream))
        require(len(tables[name]) == info[name], "chemical audit counts")
    records = {(r["scope"], r["candidate_id"]): r["smiles"] for r in tables["structures"]}
    require(
        len(records) == info["structures"]
        and len(set(records.values())) == info["graphs"]
        and all(r["feasible"] == "True" for r in tables["structures"]),
        "invalid structure table",
    )
    for scope, path in sources.items():
        block = info["scopes"][scope]
        edits = [e for e in tables["edits"] if e["scope"] == scope]
        require(
            block["sdf_sha256"] == sha((root / path).read_bytes())
            and block["constraints_sha256"] == digest(info["constraints"][scope])
            and block["structures"] == sum(k[0] == scope for k in records)
            and block["edits"] == len(edits)
            and block["by_arm"] == Counter(e["arm"] for e in edits)
            and all(records[scope, e["candidate_id"]] == e["smiles"] for e in edits),
            "chemical audit source " + scope,
        )
    for cid, locked in read(root / "abl1/stability/analysis.json")["candidates"].items():
        require(records["abl1_lineages", cid] == locked["smiles"], "locked graph")
    return {k: info[k] for k in ("structures", "edits", "graphs")}


def verify(root):
    files = inventory(root)
    live = {k: real_run(root / "nano" / k) for k in ("abl1", "glue/panel")}
    trace = events(root / "nano/glue")
    report = read(root / "overview.json")
    require(
        trace["id"] == report["new_job"]
        and live["abl1"]["id"] == report["nano"]["locked"]
        and live["glue/panel"]["id"] == report["glue"]["locked"],
        "overview bindings",
    )
    counts, efforts = compare_efforts(root, report)
    for k in ("first", "strict"):
        counts[k] = trials(root / k)
        require(counts[k]["exhaustiveness"] == 2, "study effort")
    selected = decision(root / "abl1/lineages")
    sensitivity = stability(root / "abl1/stability", read(root / "abl1/lineages/analysis.json"))
    return dict(
        files=files,
        live=live,
        replay=replay_checks(root),
        chemistry=graph_records(root),
        workers=worker_checks(root / "abl1"),
        matched=efforts,
        research=trace,
        offline=counts,
        lineages=selected,
        stability=sensitivity,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory.resolve()), indent=2))
