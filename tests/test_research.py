"""Evidence desk integration checks, deliberately independent of chemistry engines."""

import json
import sqlite3
import threading

import pytest
import requests

from ligand_opt import research
from ligand_opt.activity import Journal, activity, trace_call, trace_decision, verify
from ligand_opt.research import Question, Review
from ligand_opt.studio import Studio
from ligand_opt.utils import write_json

KEY = "7" * 32


def run(root, **fields):
    j = Journal(root)
    q = Question(**fields)
    j.emit(KEY, "task.created", "understand", q.state(), actor="user")
    Review(j, root, KEY, q).run()
    return j.export(KEY)


def snapshot(root):
    write_json(
        root / "datasets/target-references/prepared/local.json",
        {
            "target": {"uniprot_id": "P00520"},
            "retrieved_at": "2026-01-01",
            "sources": {
                "uniprot": {
                    "status": "ok",
                    "data": {
                        "accession": "P00520",
                        "organism": "fixture",
                        "sequence": "DO_NOT_PROJECT",
                    },
                    "requests": [{"url": "https://example.org/fixture"}],
                }
            },
        },
    )


def test_rule_route_and_record_provenance(tmp_path):
    snapshot(tmp_path)
    result = run(tmp_path, question="What is P00520?")
    assert result["run"]["status"] == "completed" and not result["training_approved"]
    events = result["events"]
    assert not any(e["actor"] == "model" for e in events)
    assert events[1]["data"]["objective"] == "identity"
    assert events[2]["data"]["steps"] == ["snapshot_lookup"]
    finding = events[-1]["data"]["findings"][0]
    row = events[finding["evidence"] - 1]
    assert (
        row["origin"] == "snapshot"
        and row["data"]["observation"]["record"]["organism"] == "fixture"
    )
    assert events[row["parent"] - 1]["data"]["input"] == {"identifier": "P00520"}
    assert "DO_NOT_PROJECT" not in json.dumps(result)
    assert Journal(tmp_path).export(KEY) == result


def test_missing_data_are_explicit(tmp_path):
    result = run(tmp_path, question="复核 P53779 的报告")
    assert result["run"]["status"] == "needs_input"
    with pytest.raises(ValueError):
        Question(question="old classifier", model=True)
    assert {"archive_missing", "record_missing"} == set(result["events"][-1]["data"]["gaps"])


def test_id_overlap_no_measurements_exported(tmp_path):
    data = "id,split,value\na,train,PRIVATE\na,test,\nb,train,12"
    result = run(tmp_path, question="检查数据泄漏", table=data)
    obs = next(e["data"]["observation"] for e in result["events"] if e["event"] == "tool.completed")
    assert obs["cross_split_ids"] == obs["missing_cells"] == 1
    assert "PRIVATE" not in json.dumps(result)
    assert result["events"][-1]["data"]["findings"][0]["verdict"] == "overlap_detected"


def test_failed_check_keeps_independent_observations(tmp_path):
    snapshot(tmp_path)
    result = run(tmp_path, question="数据集 P00520", table="id,split\nwrong")
    assert result["run"]["status"] == "needs_input"
    assert [f["verdict"] for f in result["events"][-1]["data"]["findings"]] == [
        "invalid_csv",
        "record_found",
    ]
    assert any(e["event"] == "plan.revised" for e in result["events"])


def test_identity_conflict_and_ambiguous_matching(monkeypatch, tmp_path):
    monkeypatch.setattr(
        research,
        "archives",
        lambda root: [dict(id=id, pdb="1IEP", uniprot="P00520") for id in ["a" * 32, "b" * 32]],
    )
    monkeypatch.setattr(
        research, "review_archive", lambda *_: pytest.fail("invalid archive lookup")
    )
    one = run(tmp_path / "a", question="Review P00520")
    two = run(tmp_path / "b", question="Review P53779", archive="a" * 32)
    assert "choose_archive" in one["events"][-1]["data"]["gaps"]
    assert "identity_conflict" in two["events"][-1]["data"]["gaps"]


def test_offline_has_priority_over_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(research, "lookup_citation", lambda *_: pytest.fail("unexpected network"))
    result = run(tmp_path, question="查询文献", provider="pubmed", pmid="123", constraints="离线")
    assert result["events"][-1]["data"]["gaps"] == ["offline"]


def test_doi_and_pmid_mismatch_requires_review(tmp_path, monkeypatch):
    def source(provider, doi, pmid=""):
        assert doi == "10.1000/3k1k"
        if provider == "crossref":
            assert pmid == ""
            return {"doi": doi}
        assert pmid == "123" and provider == "europe_pmc"
        return {"expected_pmid": pmid, "pmid": "321", "match": False}

    monkeypatch.setattr(research, "doi_citation", source)
    monkeypatch.setattr(research, "citation", lambda *a: {"pmid": "123"})
    saved = run(tmp_path, question="Verify DOI 10.1000/3K1K. PMID 123")
    assert saved["events"][1]["data"]["target"] == ""
    assert saved["events"][1]["data"]["available_checks"] == ["crossref", "europe_pmc", "pubmed"]
    assert saved["events"][-1]["data"]["gaps"] == ["doi_pmid_conflict"]
    assert saved["run"]["status"] == "needs_input"


def test_doi_ambiguity_and_offline(tmp_path, monkeypatch):
    from ligand_opt import review_agent

    monkeypatch.setattr(review_agent, "run_review", lambda *a: pytest.fail("unexpected network"))
    for gap, question in (
        ("offline", "离线核查 DOI 10.1234/demo"),
        ("ambiguous_doi", "DOI 10.1234/other"),
    ):
        result = run(tmp_path / gap, question=question, doi="10.1234/demo", engine="codex_api")
        assert result["events"][1]["data"]["available_checks"] == []
        assert result["events"][-1]["data"]["gaps"] == [gap]


def test_metadata_links_do_not_resolve_claims(tmp_path, monkeypatch):
    def lookup(source, doi, pmid=""):
        if source == "crossref":
            return {"doi": doi.upper()}
        return {"doi": doi, "expected_pmid": pmid, "pmid": pmid, "match": True}

    monkeypatch.setattr(research, "doi_citation", lookup)
    monkeypatch.setattr(research, "citation", lambda provider, pmid: {"pmid": pmid})
    for text, expected in [
        ("Do DOI 10.1234/ABC and PMID 123 match?", "completed"),
        (
            "核对 DOI 10.1234/ABC 和 PMID 123。仅凭题录能否证明泛素化必然导致蛋白降解？",
            "needs_input",
        ),
        ("Does PMID 123, DOI 10.1234/ABC, establish protein degradation?", "needs_input"),
    ]:
        result = run(tmp_path / str(len(text)), question=text)
        assert result["run"]["status"] == expected
        final = result["events"][-1]["data"]
        assert final["experimentally_validated"] is False
        summary = final["evidence_summary"]
        assert summary["returned"] == 3
        assert summary["failed"] == 0 and not summary["unlinked"]
        assert summary["citations"] == [
            dict(
                identifiers=["DOI 10.1234/abc", "PMID 123"],
                evidence=[f["evidence"] for f in final["findings"]],
                conflict=False,
            )
        ]
        assert (summary["claim_status"] == "unresolved") == (expected == "needs_input")
        assert ("experimental_evidence_required" in final["gaps"]) == (expected == "needs_input")


def test_grouping_uses_only_returned_identifiers_and_handles_bridge_records():
    def completed(n, tool, **observation):
        return {
            "seq": n,
            "actor": "tool",
            "event": "tool.completed",
            "data": {"tool": tool, "observation": observation},
        }

    records = [
        completed(1, "crossref", doi="10.1234/demo", title="Same title"),
        completed(2, "pubmed", pmid="123", title="Same title"),
        completed(3, "pdb_publication", expected_pmid="123", title="Same title"),
        completed(4, "pubmed", pmid="456", title="Same title"),
        {"seq": 5, "event": "tool.failed", "actor": "tool", "data": {"tool": "semantic-scholar"}},
        completed(6, "snapshot_lookup", pmid="123"),
    ]
    summary = research.evidence_summary(records, [])
    assert len(summary["citations"]) == 3
    assert summary["unlinked"] == [3] and summary["failed"] == 1 and summary["returned"] == 5
    records.append(completed(7, "europe_pmc", doi="10.1234/DEMO", pmid="123"))
    summary = research.evidence_summary(records, [])
    assert [g["evidence"] for g in summary["citations"]] == [[1, 2, 7], [4]]
    records.append(completed(8, "europe_pmc", doi="10.1234/demo", pmid="456"))
    summary = research.evidence_summary(records, [])
    assert len(summary["citations"]) == 1 and summary["citations"][0]["conflict"]


def pdb_fixture(chain):
    return "REMARK PRIVATE_FILE\n" + "ATOM  ".ljust(21) + chain + " " * 8 + "   0.000" * 3


def test_local_file_roles_are_independent_and_private(tmp_path, monkeypatch):
    from ligand_opt import review_agent

    def unexpected(*args):
        pytest.fail("offline task contacted an external service")

    monkeypatch.setattr(review_agent, "run_review", unexpected)
    monkeypatch.setattr(research, "citation", unexpected)
    monkeypatch.setattr(research, "publication", unexpected)
    fields = dict(question="离线核查文件", engine="codex_api", structure=pdb_fixture("A"))
    saved = run(tmp_path, **fields, binder_structure=pdb_fixture("B"))
    assert saved["run"]["status"] == "completed"
    assert "PRIVATE_FILE" not in json.dumps(saved)
    events = saved["events"]
    assert events[1]["data"]["planner"] == "rule"
    assert events[1]["data"]["available_checks"] == ["structure_inventory", "binder_inventory"]
    assert not any(r["actor"] == "model" for r in events)
    records = [r["data"] for r in events if r["event"] == "tool.completed"]
    assert [d["observation"]["chains"] for d in records] == [["A"], ["B"]]
    for row in events:
        if row["event"] == "tool.started":
            assert set(row["data"]["input"]) == {"bytes", "sha256"}

    dup = run(tmp_path / "duplicate", **fields, binder_structure=pdb_fixture("A"))
    assert dup["events"][-1]["data"]["gaps"] == ["duplicate_structure"]
    broken = run(tmp_path / "broken", **fields, binder_structure=pdb_fixture("B")[:-8] + "     nan")
    assert broken["run"]["status"] == "needs_input"
    assert [f["verdict"] for f in broken["events"][-1]["data"]["findings"]] == [
        "file_inventoried",
        "invalid_pdb",
    ]
    blocked = run(tmp_path / "blocked", **{**fields, "question": "Offline PDB 3K1K PMID 123"})
    assert blocked["events"][1]["data"]["available_checks"] == ["structure_inventory"]
    assert "offline" in blocked["events"][-1]["data"]["gaps"]


def test_task_filters_checks_and_model_selects_subset(tmp_path, monkeypatch):
    from ligand_opt import review_agent

    def select(review, selected, steps, gaps):
        tools = review_agent.ReviewTools(review, selected, steps, gaps)
        assert set(tools.steps) == {"pubmed", "semantic-scholar", "pdb_publication"}
        assert tools.plan(["binder_inventory"]).get("error")
        names = ["pdb_publication", "pubmed"]
        assert tools.plan(names)["remaining"] == names
        results = [tools.tool(name)() for name in names]
        assert tools.submit([r["evidence"] for r in results])["submitted"]
        review.finish(selected, tools.findings, gaps)

    def lookup(provider, pmid):
        assert (provider, pmid) == ("pubmed", "123")
        return {"pmid": pmid}

    def primary(pdb, pmid):
        assert (pdb, pmid) == ("3K1K", "123")
        return {"expected_pmid": pmid, "match": False}

    monkeypatch.setattr(review_agent, "run_review", select)
    monkeypatch.setattr(research, "citation", lookup)
    monkeypatch.setattr(research, "publication", primary)
    saved = run(tmp_path, question="PDB ID: 3k1k 的原始论文是 PMID：123 吗", engine="codex_api")
    assert saved["run"]["status"] == "needs_input"
    events = saved["events"]
    assert events[1]["data"]["planner"] == "model"
    assert [r["data"]["tool"] for r in events if r["event"] == "tool.started"] == [
        "pdb_publication",
        "pubmed",
    ]
    assert events[-1]["data"]["gaps"] == ["citation_conflict"]


@pytest.mark.parametrize(
    "fields,gap",
    [
        (dict(question="PMID 123 和 PMID 345"), "ambiguous_pmid"),
        (dict(question="PMID 123", pmid="456"), "ambiguous_pmid"),
        (dict(question="Review P00520", target="P53779"), "target_conflict"),
        (dict(question="编辑 Binder 蛋白", binder_structure=pdb_fixture("A")), "scope_required"),
        (dict(question="Optimize the binder", target="P00520"), "scope_required"),
    ],
)
def test_ambiguous_or_unsupported_task_does_not_start_agent(tmp_path, monkeypatch, fields, gap):
    from ligand_opt import review_agent

    monkeypatch.setattr(review_agent, "run_review", lambda *_: pytest.fail("agent started"))
    result = run(tmp_path, engine="codex_api", **fields)
    assert result["events"][1]["data"]["available_checks"] == []
    assert result["run"]["status"] == "needs_input"
    assert gap in result["events"][-1]["data"]["gaps"]


def test_binder_identifier_and_reference_stay_separate(tmp_path):
    snapshot(tmp_path)
    result = run(tmp_path, question="Check P00520 and 3K1K metadata", binder="P00520")
    rows = [e["data"] for e in result["events"] if e["event"] == "tool.started"]
    assert [(r["tool"], r["input"]["identifier"]) for r in rows] == [
        ("snapshot_lookup", "3K1K"),
        ("binder_snapshot", "P00520"),
    ]
    assert result["events"][-1]["data"]["gaps"] == ["record_missing"]


def test_design_observer_only_records_safe_summary(tmp_path):
    j = Journal(tmp_path)
    j.emit(KEY, "task.created", "resolve", {"question": "Fixture"}, kind="design")
    token = activity.set(
        lambda event, payload, parent: j.emit(KEY, event, "search", payload, parent=parent)
    )
    try:
        start = trace_call("tool.started", "get_history", {"offset": 2, "token": "PRIVATE"})
        trace_call(
            "tool.completed",
            "get_history",
            {"candidates": [{"name": "PRIVATE"}], "total": 4},
            start,
        )
        trace_decision("lock_selection", {"candidate_id": "c0000", "raw": "PRIVATE"})
    finally:
        activity.reset(token)
    result = j.export(KEY)
    assert "PRIVATE" not in json.dumps(result)
    assert result["events"][2]["parent"] == start
    assert result["events"][3]["data"]["state"] == {"candidate_id": "c0000"}


def test_journal_rejects_tampering_and_terminal_updates(tmp_path):
    result = run(tmp_path, question="Where is the dataset?")
    j = Journal(tmp_path)
    assert j.emit(KEY, "tool.started", "fake", {}) is None
    events = result["events"]
    with pytest.raises(ValueError):
        verify(events[:1] + events[2:])
    with sqlite3.connect(j.path) as db:
        db.execute("UPDATE events SET data=? WHERE seq=2", (json.dumps({**events[1], "data": {}}),))
    with pytest.raises(ValueError):
        j.export(KEY)


def test_restart_marks_dead_worker_interrupted(tmp_path):
    j = Journal(tmp_path)
    j.emit(KEY, "task.created", "understand", {"question": "test"})
    with sqlite3.connect(j.path) as db:
        db.execute("UPDATE owners SET pid=2147483646")
    assert Journal(tmp_path).export(KEY)["run"]["status"] == "interrupted"


def test_live_sse_resumption_cancel_and_local_boundaries(tmp_path, monkeypatch):
    (tmp_path / "design.js").write_text("")
    entered, release = threading.Event(), threading.Event()

    def slow(*args):
        entered.set()
        assert release.wait(5)
        return {"found": False}

    monkeypatch.setattr(research, "record", slow)
    with Studio(tmp_path, tmp_path, 0) as app:
        worker = threading.Thread(target=app.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{app.server_port}/api/research"
            headers = {"X-LigOpt-Research": "1"}
            data = {"question": "Check P00520"}
            assert requests.post(base, json=data, timeout=3).status_code == 403
            assert (
                requests.post(
                    base, json=data, headers={**headers, "Origin": "http://outside"}, timeout=3
                ).status_code
                == 403
            )
            assert (
                requests.post(
                    base, json={**data, "shell": "echo"}, headers=headers, timeout=3
                ).status_code
                == 400
            )
            response = requests.post(base, json=data, headers=headers, timeout=3)
            assert response.status_code == 202 and entered.wait(3)
            url = base + "/" + response.json()["id"]
            with requests.get(url + "/events", stream=True, timeout=3) as stream:
                assert next(stream.iter_lines(chunk_size=1)) == b"id: 1"
                assert requests.post(url + "/cancel", headers=headers, timeout=3).status_code == 200
            release.set()
            response = requests.get(
                url + "/events?after=0", headers={"Last-Event-ID": "2"}, timeout=3
            )
            assert "id: 3" in response.text and "id: 2" not in response.text
            assert "event: end" in response.text
            saved = requests.get(url + "/export", timeout=3).json()
            assert saved["run"]["status"] == "cancelled"
            assert len(saved["events"]) == 5
        finally:
            release.set()
            app.shutdown()
            worker.join()
