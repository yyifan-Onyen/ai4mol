"""Assemble a cited report from the actions and responses in this run only."""

import json

from . import bindingdb
from .evidence import ASSAY_TOOL
from .target_references import REFERENCE_TOOLS
from .utils import write_json


def evidence_type(tool, observation):
    if "error" in observation or observation.get("status") in {"failed", "unavailable"}:
        return "unavailable"
    if tool in {"read_alphafold_db", "read_string_partners"}:
        return "prediction"
    if tool == bindingdb.TOOL:
        return "historical_assay" if observation["data"]["records"] else "no_records"
    if tool in REFERENCE_TOOLS:
        return "knowledge"
    if tool == "edit_ligand":
        return "hypothesis"
    if tool == ASSAY_TOOL:
        return "experiment" if observation.get("hits") else "no_records"
    if tool == "read_experimental_history":
        return "experiment" if observation["records"] else "no_records"
    if tool == "memory_examples":
        return "history"
    if "method" in observation or tool in {
        "inspect_contact_evidence",
        "interface_scan",
        "inspect_pose_agreement",
        "check_candidate_assay",
    }:
        return "prediction"
    return "decision" if tool in {"continue_search", "submit_candidate"} else "context"


def trace_rows(folder, rounds):
    for i, trial in enumerate(rounds, 1):
        ledger = folder / trial["round"] / "tool_calls.jsonl"
        for line in ledger.read_text().splitlines():
            call = json.loads(line)
            args = call["arguments"]
            yield dict(
                ref=f"R{i}.{call['index']}",
                decision=args.get("note"),
                tool=call["tool"],
                choice=args.get("choice"),
                observation=call["result"],
                kind=evidence_type(call["tool"], call["result"]),
            )


def describe(event):
    row = event["observation"]
    prefix = f"{event['ref']} · {event['tool']}({event['choice']})"
    if event["kind"] == "unavailable":
        reason = row.get("reason", row.get("error", "unavailable"))
        if reason == "PredictionBudgetExceeded":
            reason = "无匹配缓存，且本轮没有剩余的新预测预算"
        return f"{prefix} · {reason}"
    if event["tool"] == bindingdb.TOOL:
        data = row["data"]
        records = data["records"]
        label = row.get("protein", data["accession"])
        source = f"{event['ref']} · [{label} / BindingDB]({data['url']})"
        if data.get("additional_url"):
            source += f" · [补充索引]({data['additional_url']})"
        if not records:
            return f"{source} · 本次查询范围内未找到记录，不能推断无活性。{data['scope']}"
        measures = []
        for r in records:
            ligand = "BDBM" + r["monomer_id"]
            if r.get("url"):
                ligand = f"[{ligand}]({r['url']})"
            measures.append(f"{ligand} {r['endpoint']} {r['relation']} {r['value_nm']} nM")
        return (
            f"{source} · 历史测量 {data['total_rows']} 条，展示 {len(records)} 条。"
            + "、".join(measures)
            + f"。{data['scope']}"
        )
    if event["tool"] in REFERENCE_TOOLS and "url" in row:
        data = row["data"]
        summary = data.get("title") or next(iter(data.get("function", [])), None)
        if summary and len(summary) > 300:
            summary = summary.split(". ")[0].rstrip(".") + "."
        if data.get("partners"):
            summary = "功能关联（不代表直接结合） " + "、".join(p["name"] for p in data["partners"])
        if "globalMetricValue" in data:
            summary = f"单体预测 {data.get('entryId')}，全局 pLDDT {data['globalMetricValue']}"
        return f"{event['ref']} · [{row['protein']} / {row['source']}]({row['url']}) · {summary or row['accession']}"
    if "method" in row:
        values = ", ".join(
            f"{k}={row[k]}"
            for k in (
                "total",
                "hits",
                "valid_geometry",
                "bridges",
                "protein_contacts",
                "binary_vina",
                "improvement",
                "cached",
            )
            if k in row
        )
        return f"{prefix} · {row['design']} · {values}"
    if event["kind"] == "hypothesis":
        return f"{prefix} · {event['decision'].split(' | ')[0]}"
    if event["tool"] == ASSAY_TOOL:
        return f"{prefix} · 历史测定记录 {row['hit_count']} 条，类似物读数不能用于验证新分子。"
    if event["kind"] == "experiment":
        return f"{prefix} · 用户报告的历史测量，待独立核实 · {len(row['records'])} 条"
    return prefix


def publish_research(folder, protocol, rounds, review):
    events = list(trace_rows(folder, rounds))
    trace = "research_trace.jsonl"
    (folder / trace).write_text(
        "".join(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n" for e in events)
    )
    groups = {
        key: [e["ref"] for e in events if e["kind"] == key]
        for key in (
            "knowledge",
            "hypothesis",
            "prediction",
            "experiment",
            "historical_assay",
            "no_records",
            "history",
            "unavailable",
        )
    }
    decision = events[-1]
    links = {
        cid: [
            e["ref"]
            for e in events
            if e["kind"] == "prediction" and e["observation"].get("candidate_id") == cid
        ]
        for cid in review["priority"]
    }
    direct_methods = json.loads((folder / rounds[0]["round"] / "agent_input.json").read_text())[
        "task"
    ]["tests_of_objective"]
    candidates = []
    for candidate in rounds[-1]["candidates"]:
        cid = candidate["candidate_id"]
        if cid == "c0000":
            continue
        proposals = [
            e["ref"]
            for e in events
            if e["tool"] == "edit_ligand" and e["observation"].get("candidate_id") == cid
        ]
        measurements = [
            e
            for e in events
            if e["kind"] == "prediction"
            and e["observation"].get("candidate_id") == cid
            and "method" in e["observation"]
        ]
        direct = [e["ref"] for e in measurements if e["tool"] in direct_methods]
        candidates.append(
            dict(
                id=cid,
                design=candidate["name"],
                proposed=proposals,
                direct_tests=direct,
                other_tests=[e["ref"] for e in measurements if e["ref"] not in direct],
                unavailable_tests=[
                    e["ref"]
                    for e in events
                    if e["kind"] == "unavailable"
                    and e["tool"] in direct_methods
                    and (e["choice"] or "").partition(":")[0] == cid
                ],
            )
        )
    observed = [
        e
        for e in events
        if e["tool"] in direct_methods
        and e["kind"] == "prediction"
        and "method" in e["observation"]
    ]
    controls = {
        (e["tool"], e["observation"]["condition"], e["choice"].split(":")[0])
        for e in observed
        if e["observation"]["control"]
    }
    comparisons = [
        dict(
            ref=e["ref"],
            candidate_id=e["observation"]["candidate_id"],
            matched_controls=sorted(
                cid
                for method, cond, cid in controls
                if method == e["tool"] and cond == e["observation"]["condition"]
            ),
        )
        for e in observed
        if not e["observation"]["control"]
    ]
    conditions = {
        (e["observation"]["candidate_id"], e["tool"], e["observation"]["condition"])
        for e in observed
        if not e["observation"]["control"]
    }
    coverage = dict(
        proposed=len(candidates),
        attempted=sum(bool(c["direct_tests"] or c["unavailable_tests"]) for c in candidates),
        evaluated=sum(bool(c["direct_tests"]) for c in candidates),
        measurements=len(comparisons),
        distinct_conditions=len(conditions),
        cached=sum(
            bool(e["observation"].get("cached"))
            for e in observed
            if not e["observation"]["control"]
        ),
        unavailable=len(groups["unavailable"]),
    )
    write_json(
        folder / "research_report.json",
        dict(
            question=protocol["goal"],
            execution=protocol["execution"],
            categories=groups,
            coverage=coverage,
            comparisons=comparisons,
            candidates=candidates,
            decision=decision["ref"],
            recommendation=review,
            evidence_by_candidate=links,
            trace=trace,
            experimentally_validated=False,
        ),
    )
    selected = "、".join(rounds[-1]["selected"]) or "未提名"
    lines = [
        "# 自主研究报告",
        "",
        f"{protocol['execution']} · {len(rounds)} 轮 · {len(events)} 次工具调用",
        "",
        protocol["goal"],
        "",
        f"## 最终决定 · {selected}",
        "",
        f"模型原始结论（{decision['ref']}） · {review['conclusion']}",
        "",
        f"共提出 {coverage['proposed']} 个候选，尝试直接评估 {coverage['attempted']} 个，"
        f"其中 {coverage['evaluated']} 个取得结果。"
        f"直接评估返回 {coverage['measurements']} 次结果，其中 {coverage['cached']} 次来自缓存。"
        f"按候选、方法和条件去重后共 {coverage['distinct_conditions']} 组。"
        f"另有 {coverage['unavailable']} 次调用未取得结果。",
        "",
        review["context"],
        "",
    ]
    for cid, refs in links.items():
        lines.append(f"- {cid} · {', '.join(refs)}")
    if comparisons:
        lines.extend(["", "本次运行按相同方法和条件匹配的对照如下。", ""])
        for item in comparisons:
            lines.append(
                f"- {item['ref']} · {item['candidate_id']} · {', '.join(item['matched_controls']) or '未取得同条件对照'}"
            )
    if candidates:
        lines.extend(
            [
                "",
                "## 候选与证据索引",
                "",
                "| ID | 分子 | 提出 | 直接评估 | 辅助评估 | 未取得结果的直接评估 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in candidates:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["id"],
                        row["design"],
                        ", ".join(row["proposed"]),
                        ", ".join(row["direct_tests"])
                        or ("缺测" if row["unavailable_tests"] else "未测"),
                        ", ".join(row["other_tests"]) or "未测",
                        ", ".join(row["unavailable_tests"]) or "—",
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "编号 R2.3 表示第 2 轮第 3 次调用。缺测表示尝试后未取得结果，不能判为分子失败。"
            "模型的理由和复盘仅表示当时的判断，工具返回值见逐步记录。",
        ]
    )
    if any(e["observation"].get("interpretation") for e in events):
        lines.extend(
            [
                "",
                "三元结果中，hits 统计几何合格、保留参考口袋且新增基团距 YY1 不超过 4 Å 的构象。"
                "bridges 统计完整配体接触。两者均不能证明稳定性。cached=True 表示复用预测，重复读取不增加样本量。",
            ]
        )
    for kind, heading in [
        ("knowledge", "已有知识"),
        ("hypothesis", "研究假设"),
        ("prediction", "计算预测"),
        ("historical_assay", "BindingDB 历史测量"),
        ("no_records", "查询范围内无匹配记录"),
        ("experiment", "实验验证证据"),
        ("history", "主动读取的历史记录"),
        ("unavailable", "未取得的结果"),
    ]:
        if kind in {"historical_assay", "no_records"} and not groups[kind]:
            continue
        lines.extend(["", "## " + heading, ""])
        if kind == "historical_assay":
            lines.extend(
                [
                    "测量仅适用于原配体和原测定条件。不同终点需分开解读，无法据此验证新候选或三元复合物稳定性。",
                    "",
                ]
            )
        lines.extend("- " + describe(e) for e in events if e["kind"] == kind)
        if kind == "hypothesis":
            for i, r in enumerate(rounds, 1):
                if change := r["reflection"].get("proposed_change"):
                    lines.append(f"- 第 {i} 轮复盘提出的待检验假设 · {change}")
        if not lines[-1]:
            lines.append(
                "本次没有取得实验验证证据。" if kind == "experiment" else "本次无此类记录。"
            )
    lines.extend(["", "完整的决策、工具参数与观测见 [逐步记录](research_trace.jsonl)。", ""])
    (folder / "research_report.md").write_text("\n".join(lines))
    return [trace, "research_report.json", "research_report.md"]
