"""Post-screen checks and reproducible interpretation. Never change the primary ranking."""

from __future__ import annotations

import csv
from statistics import mean

from .glue_geometry import pose_metrics
from .glue_local import local_check
from .glue_openfold import assess as openfold_assess
from .glue_predict import SAMPLES, SEEDS, predict
from .utils import write_json
from .workflow_replay import verify_submission

HOLDOUT = 307
BINARY_SEEDS = (2027, 2028, 2029)
CHECKS = {
    "boltz_seed": HOLDOUT,
    "openfold3_seed": 2026,
    "paired_vina_seeds": BINARY_SEEDS,
    "contact_A": 4.0,
    "priority": "Pass primary, then at least half in each check. Maximize minimum fraction, mean fraction, then primary rank. Exploratory only.",
}


def holdout(root, info, rows, output):
    data = root / "datasets/crbn_yy1"
    cache = root / "datasets/boltz/prepared"
    results = {}
    for row in rows:
        cid = row["candidate_id"]
        path = predict(data, row["smiles"], HOLDOUT, cache, data / "prepared/holdout")
        samples = [
            pose_metrics(f, data, info, row["smiles"], row["site"])
            for f in sorted(path.glob("complex_model_*.cif"))
        ]
        if len(samples) != SAMPLES:
            raise ValueError(f"Incomplete seed {HOLDOUT} for {cid}")
        hits = sum(s["geometry_ok"] and s["added_within_A"]["4.0"] for s in samples)
        results[cid] = dict(
            seed=HOLDOUT,
            path=path,
            samples=samples,
            smiles=row["smiles"],
            contacts=hits if row["site"] else None,
        )
        write_json(output / f"holdout/{cid}.json", results[cid])
    return results


def paired_vina(panel, task, output, selected):
    out = output / "binary_check"
    out.mkdir()
    scores = []
    if selected != "c0000":
        for seed in BINARY_SEEDS:
            check = verify_submission(
                panel, seed, task.docking.exhaustiveness, output=out / str(seed)
            )
            raw = check["results"]
            scores.append(round(raw["c0000"]["score"] - raw[selected]["score"], 3))
    result = dict(
        submitted=selected,
        improvements=scores,
        threshold=task.min_improvement,
        met=sum(v >= task.min_improvement for v in scores),
        seeds=BINARY_SEEDS if scores else [],
    )
    write_json(out / "scores.json", result)
    return result


def prioritize(table):
    """Rank only candidates with a majority or tie in every auxiliary check."""
    eligible = []
    for row in table:
        if not row["passed"]:
            continue
        support = []
        for key, total in (("holdout", 3), ("openfold3", 5), ("local", 6)):
            n = row[key]
            if type(n) is not int or not 0 <= n <= total:
                raise ValueError(f"Invalid {key} counts")
            support.append(n / total)
        if min(support) >= 0.5:
            eligible.append((-min(support), -mean(support), row["rank"], row["candidate_id"]))
    return [item[-1] for item in sorted(eligible)]


def interpret(result, paired, apo):
    table = {c["candidate_id"]: c for c in result["candidates"]}
    priority = prioritize(table.values())
    lead = table[priority[0]] if priority else None
    first = table.get(result["ternary_selected"])
    binary = table[result["binary_submitted"]]
    parent = table["c0000"]
    delta = parent["binary_vina"] - binary["binary_vina"]
    if lead:
        conclusion = (
            f"优先复核 {lead['name']}。新增基团在主筛选的 "
            f"{lead['valid_4.0A_seed_17'] + lead['valid_4.0A_seed_101']}/6 个姿势中通过几何与接触检查。"
            f"补充种子为 {lead['holdout']}/3，OpenFold3 为 {lead['openfold3']}/5，"
            f"局部对接后为 {lead['local']}/6。"
        )
    else:
        conclusion = "本轮没有候选同时符合主筛选和三项复核的要求，暂不推荐。"
    ranking = (
        f"主筛选首位为 {first['name']}，共 {len(result['passed'])} 个修改通过。"
        if first
        else "没有修改通过主筛选。"
    )
    if first and first != lead:
        ranking += f"该分子三项复核分别为 {first['holdout']}/3、{first['openfold3']}/5、{first['local']}/6。"
    if paired["improvements"]:
        values = "、".join(f"{s:+.3f}" for s in paired["improvements"])
        binary_text = (
            f"仅对 CRBN 对接时提交了 {binary['name']}。初次评分比母体改善 {delta:+.3f} kcal/mol。"
            f"换种子后的改善为 {values} kcal/mol，{paired['met']}/{len(paired['improvements'])} 次达到 {paired['threshold']} 的阈值。"
        )
    else:
        binary_text = "二元对接保留了母体，未做两个不同分子的配对复查。"
    context = (
        f"母体在 {parent['poses_with_YY1']}/6 个主模型中已接触 YY1。无配体时，OpenFold3 仍有 "
        f"{apo}/5 个模型预测 YY1 第二锌指与 CRBN 相距不超过 4 Å。接触频率不能证明诱导招募。"
    )
    limits = "同源序列比对和重复采样存在相关性。局部复查固定了蛋白，未模拟完整 E3 复合物、DNA 和细胞环境。稳定结合、协同性、泛素化与降解均未经实验确认。"
    return dict(
        recommended=priority[0] if priority else None,
        priority=priority,
        conclusion=conclusion,
        primary=ranking,
        binary=binary_text,
        context=context,
        limitations=limits,
        paired_vina=paired,
        apo_openfold3=apo,
        rule=CHECKS["priority"],
    )


def validate(root, info, task, panel, rows, result, output, stage):
    stage("holdout", seed=HOLDOUT)
    extra = holdout(root, info, rows, output)
    stage("openfold3")
    of = openfold_assess(root, info, rows, output)
    stage("local_check")
    local = local_check(root / "datasets/crbn_yy1", info, task, rows, output)
    stage("paired_vina")
    pairs = paired_vina(panel, task, output, result["binary_submitted"])
    for c in result["candidates"]:
        cid = c["candidate_id"]
        if (
            len(local[cid]) != SAMPLES * len(SEEDS)
            or of[cid]["smiles"] != c["smiles"]
            or extra[cid]["smiles"] != c["smiles"]
        ):
            raise ValueError(f"Inconsistent auxiliary results for {cid}")
        c.update(
            holdout=extra[cid]["contacts"],
            openfold3=of[cid]["valid_contacts"],
            openfold3_valid=sum(s["geometry_ok"] for s in of[cid]["samples"]),
            local=sum(bool(s["retained"]) for s in local[cid]) if c["site"] else None,
        )
    result["review"] = interpret(result, pairs, of["apo"]["zf2_at_crbn"])
    write_json(output / "review.json", result["review"])
    with (output / "comparison.csv").open("w", newline="") as stream:
        columns = [
            "candidate_id",
            "name",
            "panel",
            "rank",
            "passed",
            "valid_4.0A_seed_17",
            "valid_4.0A_seed_101",
            "holdout",
            "openfold3",
            "local",
            "review_rank",
            "median_added_A",
            "binary_vina",
            "smiles",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        order = result["review"]["priority"]
        for c in sorted(result["candidates"], key=lambda r: r["rank"] or 999):
            cid = c["candidate_id"]
            writer.writerow(dict(**c, review_rank=order.index(cid) + 1 if cid in order else None))
    if result["passed"]:
        (output / "shortlist.sdf").write_bytes(
            b"".join((output / f"{cid}.sdf").read_bytes() for cid in result["passed"])
        )
