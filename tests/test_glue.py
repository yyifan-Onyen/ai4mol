"""Route, state, atom mapping and seed-level regression tests. No GPU or account required."""

import json
import threading
from pathlib import Path

import pytest
import requests
import yaml
from rdkit import Chem

from ligand_opt import glue, glue_predict, glue_run, studio
from ligand_opt.chemistry import apply_edit, canonical, molecule
from ligand_opt.glue_geometry import atom_names, heavy_map, prescreen
from ligand_opt.harness_history import harness_history
from ligand_opt.models import Edit
from ligand_opt.utils import sha256, source_sha256, write_json

LWK = "O=C1CC[C@H](N2Cc3cc(C4CCN(Cc5ccccc5)CC4)ccc3C2=O)C(=O)N1"


def proposal(smiles, site, fragment="[*]F"):
    e = Edit(operation="attach", atom_index=site - 1, fragment_smiles=fragment, rationale="test")
    return dict(
        name=f"F@{site}",
        site=site,
        allowed=True,
        smiles=apply_edit(smiles, e),
        edit=e.model_dump(),
        hits=3,
        median_distance_A=3.1,
    )


def test_numbering_symmetry_and_stereo():
    assert canonical(LWK) == LWK
    parent = molecule(LWK)
    assert Chem.MolToInchiKey(parent) == "OMISHRJQMYQPMG-QFIPXVFZSA-N"
    assert proposal(LWK, 17)["smiles"] == proposal(LWK, 21)["smiles"]
    assert proposal(LWK, 24)["smiles"] != proposal(LWK, 25)["smiles"]
    for site in (9, 17, 21, 24, 25):
        for fragment in ("[*]F", "[*]C", "[*]Cl", "[*]OC", "[*]C#N"):
            child = molecule(proposal(LWK, site, fragment)["smiles"])
            match, extra = heavy_map(parent, child, site)
            assert len(match) == 31
            assert len(extra) == (2 if fragment in ("[*]OC", "[*]C#N") else 1)
            assert len(set(atom_names(child))) == child.GetNumAtoms()
    child = molecule(proposal(LWK, 24)["smiles"])
    with pytest.raises(ValueError):
        heavy_map(parent, child, 25)
    with pytest.raises(ValueError):
        heavy_map(molecule(LWK.replace("@H", "@@H")), child, 24)


@pytest.fixture
def panel(task, tmp_path, monkeypatch):
    def fake_dock(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        pose = directory / "best.sdf"
        pose.write_text("test only")
        return {"status": "ok", "score": -len(smiles), "pose_sdf": str(pose)}

    monkeypatch.setattr(glue, "dock", fake_dock)
    monkeypatch.setattr(glue, "pocket_context", lambda _: {})
    task.budget.candidates_per_step = 2
    task.budget.max_docking_evaluations = 3
    smiles = canonical(task.initial_ligand.smiles)
    menu = [proposal(smiles, i) for i in (5, 6)]
    s = glue.GlueSession(task, tmp_path / "panel", "guided", menu)
    s.initialize()
    return s, menu


def test_required_edit_evaluate_submit_order(panel, monkeypatch):
    monkeypatch.setattr(
        "ligand_opt.session.contact_evidence", lambda t, i, c: {"candidate_id": c["candidate_id"]}
    )
    s, menu = panel
    assert set(s.panel_tools()) == {"get_task_state"}
    s.tool("get_task_state", {})
    assert set(s.panel_tools()) == {"inspect_ligand"}
    s.tool("inspect_ligand", {"candidate_id": "initial"})
    assert "edit_ligand" in s.panel_tools() and "submit_candidate" not in s.panel_tools()
    with pytest.raises(ValueError, match="remaining edit"):
        s.tool("submit_candidate", {"candidate_id": "initial"})
    cmd = dict(parent_id="initial", edits=[menu[0]["edit"]])
    with pytest.raises(ValueError, match="distinct"):
        s.tool("edit_ligand", {**cmd, "edits": cmd["edits"] * 2})
    assert s.steps == 0
    s.tool("edit_ligand", cmd)
    assert set(s.panel_tools()) == {"evaluate_candidate"}
    assert s.panel_tools()["evaluate_candidate"]["properties"]["candidate_id"]["enum"] == ["c0001"]
    with pytest.raises(ValueError, match="evaluate_candidate"):
        s.tool("edit_ligand", cmd)
    s.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert "edit_ligand" in s.panel_tools() and "submit_candidate" not in s.panel_tools()
    with pytest.raises(ValueError, match="Only"):
        s.tool("edit_ligand", {**cmd, "parent_id": "c0001"})
    s.tool("edit_ligand", dict(parent_id="initial", edits=[menu[1]["edit"]]))
    assert set(s.panel_tools()) == {"evaluate_candidate"}
    assert s.panel_tools()["evaluate_candidate"]["properties"]["candidate_id"]["enum"] == ["c0002"]
    with pytest.raises(ValueError, match="Incomplete"):
        s.tool("submit_candidate", {"candidate_id": "best"})
    s.tool("evaluate_candidate", {"candidate_id": "c0002"})
    assert set(s.panel_tools()) == {"inspect_contact_evidence"}
    s.tool("inspect_contact_evidence", {"candidate_id": "best"})
    assert set(s.panel_tools()) == {"check_candidate_assay"}
    with pytest.raises(ValueError, match="check_candidate_assay"):
        s.tool("submit_candidate", {"candidate_id": "best"})
    s.tool("check_candidate_assay", {"candidate_id": "best"})
    assert "submit_candidate" in s.panel_tools()
    assert s.tool("submit_candidate", {"candidate_id": "best"})["submitted"]["status"] == "ok"


def test_glue_panel_schema_only_offers_pending_ids(panel):
    s, menu = panel
    s.tool("get_task_state", {})
    s.tool("inspect_ligand", {"candidate_id": "initial"})
    params = s.panel_tools()["edit_ligand"]
    assert set(params["properties"]) == {"parent_id", "edits"}
    assert params["additionalProperties"] is False
    edits = params["properties"]["edits"]
    assert edits["minItems"] == edits["maxItems"] == 2
    s.tool("edit_ligand", dict(parent_id="initial", edits=[row["edit"] for row in menu]))
    ids = s.panel_tools()["evaluate_candidate"]["properties"]["candidate_id"]["enum"]
    assert ids == ["c0001", "c0002"]
    s.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert s.panel_tools()["evaluate_candidate"]["properties"]["candidate_id"]["enum"] == ["c0002"]


def test_local_policy_does_not_skip_tools(panel, monkeypatch):
    s, _ = panel
    monkeypatch.setattr(
        "ligand_opt.session.contact_evidence", lambda t, i, c: {"candidate_id": c["candidate_id"]}
    )
    glue.local_panel(s)
    assert s.tool_counts["edit_ligand"] == 1 and s.tool_counts["evaluate_candidate"] == 2
    assert s.submitted and s.submitted["status"] == "ok"
    log = [json.loads(line) for line in (s.output / "tool_calls.jsonl").read_text().splitlines()]
    assert log[-1]["tool"] == "submit_candidate" and s.calls == 3


def test_pre_screen_requires_three_models():
    with pytest.raises(ValueError, match="Three parent poses"):
        prescreen(None, [])


def test_reused_panel_must_match_receptor_and_ledger(tmp_path):
    row = proposal(LWK, 24)
    task = dict(task_id="crbn_7u8f_lwk", initial_ligand={"smiles": LWK},
                docking={"scoring_function": "vina"}, codex={"failure_credit": True})
    info = dict(smiles=LWK, sha256={"prepared_A.pdbqt": "a", "lwk.sdf": "b"})
    write_json(
        tmp_path / "protocol.json", dict(task=task, seed=42, receptor_sha256="a", reference_sha256="b")
    )
    tools = ["edit_ligand", "evaluate_candidate", "submit_candidate"]
    write_json(
        tmp_path / "summary.json",
        dict(
            tool_calls=3,
            tool_calls_by_name=dict.fromkeys(tools, 1),
            task_id=task["task_id"],
            status="completed",
            selected_candidate_id="c0001",
            initial_score=-8,
            best_score=-9,
        ),
    )
    for cid, smi, score in [("c0000", LWK, -8), ("c0001", row["smiles"], -9)]:
        folder = tmp_path / "candidates" / cid
        write_json(folder / "request.json", dict(task=task, seed=43, smiles=smi))
        write_json(folder / "docking.json", dict(score=score, status="ok", scoring_function="vina"))
    pending = dict(candidate_id="c0001", smiles=row["smiles"], status="pending", edit=row["edit"])
    scored = dict(pending, status="ok", feasible=True, parent_smiles=LWK, score=-9)
    results = [{"candidates": [pending]}, scored, {"submitted": scored}]
    args = [dict(parent_id="c0000", edits=[row["edit"]]), dict(candidate_id="c0001"),
            dict(candidate_id="c0001")]

    def ledger():
        (tmp_path / "tool_calls.jsonl").write_text(
            "".join(
                json.dumps(dict(index=i + 1, tool=name, arguments=args[i], result=results[i])) + "\n"
                for i, name in enumerate(tools)
            )
        )

    ledger()
    assert glue_run.checked_panel(tmp_path, [row], info)[1]["c0001"] == row
    info["sha256"]["prepared_A.pdbqt"] = "different"
    with pytest.raises(ValueError, match="receptor or reference"):
        glue_run.checked_panel(tmp_path, [row], info)
    info["sha256"]["prepared_A.pdbqt"] = "a"
    args[1]["candidate_id"] = "c0000"
    ledger()
    with pytest.raises(ValueError, match="inconsistent evaluation"):
        glue_run.checked_panel(tmp_path, [row], info)
    args[1]["candidate_id"] = "c0001"
    args[0]["edits"] = [dict(row["edit"], atom_index=17)]
    ledger()
    with pytest.raises(ValueError, match="Unapproved"):
        glue_run.checked_panel(tmp_path, [row], info)
    args[0]["edits"] = [row["edit"]]
    pending["candidate_id"] = "../c0001"
    ledger()
    with pytest.raises(ValueError, match="Invalid pending"):
        glue_run.checked_panel(tmp_path, [row], info)
    pending["candidate_id"] = "c0001"
    pending["smiles"] = LWK
    ledger()
    with pytest.raises(ValueError, match="Unapproved"):
        glue_run.checked_panel(tmp_path, [row], info)


def test_history_can_read_nested_codex_panel(tmp_path):
    folder = tmp_path / "glue_run" / "panel_codex"
    write_json(folder / "codex_metadata.json", dict(model="test", authentication="chatgpt"))
    write_json(
        folder / "protocol.json",
        dict(
            method="codex",
            started_at="2026-12-23T01:00:00",
            task=dict(task_id="crbn_7u8f_lwk", target=dict(name="CRBN A:69-442", pdb_id="7U8F")),
        ),
    )
    write_json(folder / "summary.json", dict(status="completed", tool_calls=1))
    (folder / "tool_calls.jsonl").write_text(
        json.dumps(
            dict(
                tool="edit_ligand",
                index=1,
                arguments={"edits": [{}, {}]},
                result={"candidates": [{}, {}]},
            )
        )
        + "\n"
    )
    (run,) = harness_history([tmp_path])
    assert run["target"] == "7U8F"
    record = harness_history([tmp_path], run["id"])
    assert record["count_matches"] and record["calls"][0]["input"]["edits_count"] == 2


def fake_sample(d, valid=True):
    return dict(
        geometry_ok=valid,
        anchor_rmsd_A=0.4,
        protein_iptm=0.5,
        yy1_4A=[331],
        added_YY1_4A=[327] if d <= 4 else [],
        added_closest={"distance_A": d},
        added_within_A={str(x): d <= x for x in (3.5, 4.0, 4.5)},
    )


def test_require_valid_hits_in_both_seeds():
    p = proposal(LWK, 24)
    hit, miss, clash = fake_sample(4), fake_sample(4.001), fake_sample(2.7, False)
    samples = {17: [hit] * 3, 101: [miss, hit, clash]}
    r = glue_run.aggregate("c0001", p, samples)
    assert r["raw_4A"] == [3, 2] and r["contacts"]["4.0"] == [3, 1] and not r["passed"]
    samples[101][2] = hit
    assert glue_run.aggregate("c0001", p, samples)["passed"]
    samples[101].pop()
    with pytest.raises(ValueError, match="complete"):
        glue_run.aggregate("c0001", p, samples)


def test_retain_parent_as_control():
    samples = {s: [fake_sample(3.0)] * 3 for s in (17, 101)}
    control = glue_run.aggregate("c0000", dict(name="LWK", site=None, smiles=LWK), samples)
    control.update(samples=samples)
    assert control["passed"] is None and control["contacts"] is None
    assert glue_run.select([control]) == []
    samples[101] = [fake_sample(3.5, False)] * 3
    with pytest.raises(ValueError, match="Parent geometry"):
        glue_run.select([control])


def test_glue_run_exports_named_stages_and_valid_representatives(tmp_path, monkeypatch):
    """Run the orchestration and writers, replacing only the external calculations."""
    info = {"smiles": LWK, "atom_names": [f"C{i}" for i in range(31)]}
    data = tmp_path / "datasets/crbn_yy1/prepared"
    write_json(data / "inputs.json", info)
    panel = tmp_path / "binary"
    for file in ("summary.json", "tool_calls.jsonl", "protocol.json"):
        write_json(panel / file, {})
    parent = {"name": "LWK", "site": None, "smiles": LWK}
    rows = {"c0000": parent, "c0001": proposal(LWK, 24)}
    for cid in rows:
        write_json(panel / "candidates" / cid / "docking.json", {"score": -8})
    summary = dict(
        method="guided",
        tool_calls_by_name={"edit_ligand": 1, "evaluate_candidate": 1, "submit_candidate": 1},
        tool_errors=0,
        selected_candidate_id="c0000",
        best_score=-8,
    )

    def predict(data, smiles, seed, cache, work):
        out = work / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            (out / f"complex_model_{i}.cif").write_text(f"fixture {seed}")
        return out

    def metrics(path, data, info, smiles, site):
        # The edited ligand has valid structures only in the second seed.
        return dict(fake_sample(3.0, not site or path.parent.name == "101"), model=path.name)

    monkeypatch.setattr(glue_run, "verified_inputs", lambda _: info)
    from types import SimpleNamespace

    from ligand_opt import glue_report
    from ligand_opt import glue_validation as review

    monkeypatch.setattr(glue_run, "load_task", lambda _: SimpleNamespace(min_improvement=0.5))
    monkeypatch.setattr(review, "predict", predict)
    monkeypatch.setattr(review, "pose_metrics", metrics)

    def openfold(*args):
        results = {
            cid: dict(
                smiles=r["smiles"],
                valid_contacts=0 if r["site"] else None,
                samples=[fake_sample(4)] * 5,
            )
            for cid, r in rows.items()
        }
        results["apo"] = {"zf2_at_crbn": 4}
        return results

    monkeypatch.setattr(review, "openfold_assess", openfold)
    monkeypatch.setattr(
        review, "local_check", lambda *args: {cid: [dict(retained=False)] * 6 for cid in rows}
    )
    monkeypatch.setattr(glue_report, "_illustrations", lambda *args: [{}, {}])
    monkeypatch.setattr(
        glue_run, "render_pdf", lambda root, path: (path / "CRBN_YY1.pdf").write_bytes(b"fixture")
    )

    monkeypatch.setattr(glue_run, "prescreen", lambda *args: [])
    monkeypatch.setattr(glue_run, "checked_panel", lambda *args: (summary, rows))
    monkeypatch.setattr(glue_run, "predict", predict)
    monkeypatch.setattr(glue_run, "read_pose", lambda path, info, smi: (molecule(smi),))
    monkeypatch.setattr(glue_run, "pose_metrics", metrics)
    out = tmp_path / "output"
    events = []
    run = glue_run.run_glue(
        tmp_path, out, panel=panel, progress=lambda event, fields: events.append((event, fields))
    )
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["review_source"] == "source_snapshot"
    assert protocol["source"] == source_sha256(out / "source_snapshot") == source_sha256()
    assert run["structures"] == 12 and run["passed"] == [] and run["ternary_selected"] is None
    assert ("ternary", {"candidate_id": "c0001", "name": "F@24", "seed": 17}) in events
    assert events[-1] == ("completed", {"selected": None, "recommended": None})
    assert [item[0] for item in events[-7:]] == [
        "holdout",
        "openfold3",
        "local_check",
        "paired_vina",
        "report_html",
        "report_pdf",
        "completed",
    ]
    assert run["review"]["recommended"] is None and not (out / "shortlist.sdf").exists()
    assert "暂不推荐" in (out / "report.html").read_text()
    assert (out / "holdout/c0001.json").is_file() and (out / "comparison.csv").is_file()
    assert run["artifacts"]["report.html"]
    assert run["artifacts"]["c0001.sdf"] == sha256(out / "c0001.sdf")
    assert run["artifacts"]["candidates.csv"] == sha256(out / "candidates.csv")

    assert (out / "c0001.cif").read_text() == "fixture 101"
    (mol,) = Chem.SDMolSupplier(str(out / "c0001.sdf"))
    assert mol.GetProp("candidate_id") == "c0001"
    assert mol.GetProp("SMILES") == rows["c0001"]["smiles"]
    assert mol.GetIntProp("valid_4A_seed_17") == 0 and mol.GetIntProp("valid_4A_seed_101") == 3
    assert len(Chem.SDMolSupplier(str(out / "candidates.sdf"))) == 2


def test_external_panel_must_not_stand_in_for_the_review_engine(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_glue_results import review_snapshot

    panel, run = tmp_path / "external", tmp_path / "review"
    proposal, review = (f / "source_snapshot" for f in (panel, run))
    for path in (proposal, review):
        path.mkdir(parents=True)
        (path / "glue_run.py").write_text(path.parent.name)
    legacy = {"source": source_sha256(proposal)}
    assert review_snapshot(run, panel, legacy) == proposal
    assert review_snapshot(run, panel, {"source": source_sha256(review)}) is None
    protocol = {"source": source_sha256(review), "review_source": "source_snapshot"}
    assert review_snapshot(run, panel, protocol) == review
    with pytest.raises(ValueError, match="Unknown review source"):
        review_snapshot(run, panel, dict(protocol, review_source="../external/source_snapshot"))
    (review / "glue_run.py").write_text("new code")
    with pytest.raises(ValueError, match="Changed review source"):
        review_snapshot(run, panel, protocol)


def test_template_and_bias_only_on_crbn(tmp_path):
    write_json(
        tmp_path / "prepared/inputs.json",
        dict(sequences={"A": "AAA", "T": "TTT"}, pocket_indices=[1, 3]),
    )
    inp = glue_predict.spec(tmp_path, LWK)
    assert [i["protein"]["id"] for i in inp["sequences"][:2]] == ["A", "T"]
    assert [t["chain_id"] for t in inp["templates"]] == ["A"]
    assert inp["constraints"][0]["pocket"]["contacts"] == [["A", 1], ["A", 3]]
    apo = glue_predict.spec(tmp_path, None)
    assert apo["sequences"] == inp["sequences"][:2] and "constraints" not in apo
    for smiles, full in ((None, apo), (LWK, inp)):
        assert glue_predict.spec(tmp_path, smiles, blind=True) == {
            "version": 1, "sequences": full["sequences"]
        }


def test_cache_validates_inputs_and_all_outputs(monkeypatch, tmp_path):
    from types import SimpleNamespace

    # The fake executable is not a GPU process. Keep the real allocator wrapper out of this fixture.
    monkeypatch.delenv("LIGOPT_TORCH_MEMORY_MIB", raising=False)
    folder = tmp_path / "prepared"
    write_json(folder / "inputs.json", dict(sequences={"A": "AA", "T": "TT"}, pocket_indices=[1]))
    for name in ("prepared/crbn.cif", "raw/msa/A.csv", "raw/msa/T.csv", "boltz2_conf.ckpt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        out = kwargs["cwd"] / "boltz_results_complex/predictions/complex"
        out.mkdir(parents=True)
        assert yaml.safe_load((kwargs["cwd"] / "complex.yaml").read_text())["version"] == 1
        for i in range(3):
            for pre, ext in (("", "cif"), ("confidence_", "json"), ("pae_", "npz")):
                (out / f"{pre}complex_model_{i}.{ext}").write_text("stub")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(glue_predict, "predictor_runtime", lambda *a: {"executable": "fixture"})
    monkeypatch.setattr(glue_predict.subprocess, "run", fake_run)
    args = (tmp_path, LWK, 17, tmp_path, tmp_path / "jobs")
    assert glue_predict.cached_prediction(*args) is None
    assert not args[-1].exists() and not calls
    first = glue_predict.predict(*args)
    assert glue_predict.cached_prediction(*args) == first and len(calls) == 1
    assert first == glue_predict.predict(*args) and len(calls) == 1
    (first / "complex_model_1.cif").write_text("modified")
    with pytest.raises(ValueError, match="Changed prediction"):
        glue_predict.cached_prediction(*args)
    with pytest.raises(ValueError, match="Changed prediction"):
        glue_predict.predict(*args)
    (tmp_path / "raw/msa/T.csv").write_text("changed")
    assert glue_predict.predict(*args) != first


@pytest.mark.parametrize("model", [None, "gpt-5.4-nano"])
def test_explicit_studio_route(tmp_path, monkeypatch, model):
    (tmp_path / "design.js").touch()
    ready = tmp_path / "datasets/crbn_yy1/prepared/inputs.json"
    completed = threading.Event()

    def run(root, folder, progress, **kwargs):
        assert kwargs.get("model") == model
        progress("ternary", {"candidate_id": "c0001"})
        folder.mkdir(parents=True)
        (folder / "c0001.sdf").write_bytes(b"fixture")
        completed.set()
        report = dict(status="completed", candidates=[],
                      artifacts={"c0001.sdf": sha256(folder / "c0001.sdf")})
        write_json(folder / "results.json", report)
        return dict(output_directory=str(folder), **report)

    monkeypatch.setattr(glue_run, "run_glue", run)
    monkeypatch.setattr(studio.openai_api, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "ignored")
    with studio.Studio(tmp_path, tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            root = f"http://127.0.0.1:{server.server_port}/api/research"
            url = root + ("/glue/openai" if model else "/glue")
            headers = {"X-LigOpt-Research": "1"}
            assert requests.post(url, timeout=4).status_code == 403
            assert requests.post(url, headers=headers, timeout=4).status_code == 409
            write_json(ready, {})
            assert (
                requests.post(url, json={"target": "other"}, headers=headers, timeout=4).status_code
                == 400
            )
            harness = requests.get(root, timeout=4).json()["harness"]
            assert harness["crbn_yy1"] and harness["provider"] == "openai"
            assert harness["model"] == "gpt-5.4-nano"
            if model:
                missing = requests.post(url, headers=headers, timeout=4)
                assert missing.status_code == 409 and missing.json()["error"] == "api_key_missing"
                monkeypatch.setenv("OPENAI_API_KEY", "fixture")
            response = requests.post(url, headers=headers, timeout=4)
            assert response.status_code == 202 and completed.wait(3)
            key = response.json()["id"]
            with server.journal.changed:
                assert server.journal.changed.wait_for(
                    lambda: server.journal.read(key)["run"]["status"] == "completed", timeout=3
                )
            assert server.journal.export(key)["run"]["kind"] == "glue"
            assert requests.get(root + "/" + key + "/c0001.sdf", timeout=3).content == b"fixture"
            path = tmp_path / "runs" / ("glue_" + key)
            for name in ("results.json", "c0001.sdf"):
                url = root + "/" + key + "/" + name
                assert requests.get(url, timeout=3).status_code == 200
                (path / name).write_bytes(b"{}")
                assert requests.get(url, timeout=3).status_code == 409
            assert requests.get(root + "/" + key + "/failure.json", timeout=3).status_code == 404
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_review_uses_checks_not_names_or_ids():
    from ligand_opt.glue_validation import prioritize

    def candidate(name, rank, m, n, k, passed=True):
        return dict(
            name=name,
            candidate_id=f"c{rank:04d}",
            rank=rank,
            passed=passed,
            holdout=m,
            openfold3=n,
            local=k,
        )

    choices = [
        candidate("F@25", 1, 3, 5, 1),
        candidate("other", 2, 3, 3, 3),
        candidate("third", 3, 2, 5, 5),
        candidate("missed", 4, 3, 5, 6, False),
    ]
    assert prioritize(choices) == ["c0003", "c0002"]
    assert prioritize(choices[:1]) == []
    choices[0]["local"] = 6
    assert prioritize(choices)[0] == "c0001"
    choices[0]["openfold3"] = None
    with pytest.raises(ValueError, match="openfold3"):
        prioritize(choices)


def test_openfold_cache_binds_identity_and_complete_ensemble(tmp_path, monkeypatch):
    from ligand_opt import glue_openfold as of
    from ligand_opt.utils import sha256

    cache = tmp_path / "datasets/openfold3/prepared"
    cache.mkdir(parents=True)
    binary = tmp_path / "tools/openfold3/bin/run_openfold"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"tool")
    (cache / "model").write_bytes(b"weight")
    write_json(
        cache / "weights-provenance.json", dict(file="model", sha256=sha256(cache / "model"))
    )
    monkeypatch.setattr(of, "_alignments", lambda *args: {"A/main.a3m": "data"})
    calls = []

    def run(folder, binary, cache, todo, inputs):
        calls.append(todo)
        for name in todo:
            base = folder / "predictions" / name / "seed_2026"
            base.mkdir(parents=True)
            for n in range(1, 6):
                for suffix in ("model.cif", "confidences_aggregated.json"):
                    (base / f"{name}_seed_2026_sample_{n}_{suffix}").write_text("fixture")

    monkeypatch.setattr(of, "_run", run)

    def execute(cid):
        return of.predictions(
            tmp_path,
            dict(sequences=dict(A="A", T="T")),
            [dict(candidate_id=cid, smiles=LWK)],
            tmp_path / "output",
        )[cid]

    inputs = (tmp_path, dict(sequences=dict(A="A", T="T")), [dict(candidate_id="c0008",smiles=LWK)])
    assert of.cached_predictions(*inputs) == {"c0008":False, "apo":False}
    assert not calls
    original = execute("c0008")
    assert of.cached_predictions(*inputs) == {"c0008":True, "apo":True}
    assert execute("c0001") == original and len(calls) == 1
    assert "apo" in calls[0]
    item = next(original.glob("*_model.cif"))
    item.write_text("modified")
    with pytest.raises(ValueError, match="Changed OpenFold3"):
        of.cached_predictions(*inputs)
    with pytest.raises(ValueError, match="Changed OpenFold3"):
        execute("c0008")
    item.unlink()
    with pytest.raises(ValueError, match="Incomplete OpenFold3"):
        execute("c0008")


def test_glue_explicit_openai_is_fail_closed(tmp_path, monkeypatch):
    from ligand_opt import openai_api

    monkeypatch.setattr(openai_api, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "stale")
    out = tmp_path / "should-not-start"
    with pytest.raises(openai_api.ModelError, match="api_key_missing"):
        glue_run.run_glue(tmp_path, out, model=openai_api.MODEL)
    assert not out.exists()
    with pytest.raises(openai_api.ModelError, match="Only OpenAI"):
        glue_run.run_glue(tmp_path, out, model="other")


def test_shared_studio_glue_claim(tmp_path, monkeypatch):
    """Two Studio instances sharing a DB must not start two copies of the same preset."""
    (tmp_path / "design.js").touch()
    waiting, release = threading.Event(), threading.Event()
    calls = []

    def run(root, folder, **kw):
        calls.append(folder)
        waiting.set()
        assert release.wait(5)
        return dict(output_directory=str(folder), status="completed")

    monkeypatch.setattr(glue_run, "run_glue", run)
    with (
        studio.Studio(tmp_path, tmp_path, 0) as first,
        studio.Studio(tmp_path, tmp_path, 0) as second,
    ):
        try:
            key = first.start_glue(model=studio.DEFAULT_CODEX_MODEL)
            assert waiting.wait(3)
            assert second.start_glue(model=studio.DEFAULT_CODEX_MODEL) is None
            assert len(calls) == 1 and len(second.journal.history()) == 1
        finally:
            release.set()
        with first.journal.changed:
            assert first.journal.changed.wait_for(
                lambda: first.journal.read(key)["run"]["status"] == "completed", timeout=3
            )
        assert second.start_glue() is not None
        with second.journal.changed:
            assert second.journal.changed.wait_for(
                lambda: second.journal.history()[0]["status"] == "completed", timeout=3
            )


def test_nano_control_coverage_and_map_numbers(task, tmp_path, monkeypatch):
    from jsonschema import Draft202012Validator

    from ligand_opt.glue_geometry import GROUPS

    def fake_dock(smiles, task, directory, seed):
        return {"status": "ok", "score": -int(directory.name[1:])}

    monkeypatch.setattr(glue, "dock", fake_dock)
    monkeypatch.setattr(glue, "pocket_context", lambda _: {})
    task.initial_ligand.smiles = task.constraints.scaffold_smiles = LWK
    task.budget.max_docking_evaluations = 11
    task.budget.candidates_per_step = 2
    task.budget.max_steps = 5
    menu = []
    for name in (*glue.CONTROLS, "Cl@18", "F@18", "CN@24", "CN@9", "CN@19"):
        group, site = name.split("@")
        menu.append(dict(proposal(LWK, int(site), GROUPS[group]), name=name))
    session = glue.GlueSession(task, tmp_path / "panel", "codex", menu)
    session.initialize()
    session.tool("get_task_state", {})
    inspected = session.tool("inspect_ligand", {"candidate_id": "c0000"})
    control = next(r for r in inspected["allowed_edits"] if r["name"] == "Cl@17")
    assert control["atom_index"] + 1 == control["site_1based"] == 17

    def batch(i, j):
        return dict(parent_id="c0000", edits=[menu[i]["edit"], menu[j]["edit"]])

    validator = Draft202012Validator(session.panel_tools()["edit_ligand"])
    # The wrong zero-based index 17 is a legal extension, but cannot replace Cl@17.
    assert not validator.is_valid(batch(6, 0))
    with pytest.raises(ValueError, match="distinct"):
        session.tool("edit_ligand", batch(6, 0))
    assert not session.steps
    for i, j in [(2, 1), (4, 5), (0, 3), (6, 7), (9, 8)]:
        if i == 9:
            hint = session.panel_tools()["edit_ligand"]["properties"]["edits"]["description"]
            assert "CN@24" in hint and "atom_index=23" in hint
            with pytest.raises(ValueError, match="map 24"):
                session.tool("edit_ligand", batch(9, 10))
        args = batch(i, j)
        Draft202012Validator(session.panel_tools()["edit_ligand"]).validate(args)
        children = session.tool("edit_ligand", args)["candidates"]
        assert [r["name"] for r in children] == [menu[i]["name"], menu[j]["name"]]
        for r in children:
            session.tool("evaluate_candidate", {"candidate_id": r["candidate_id"]})
    assert session.steps == 5 and session.proposals == 10 and session.calls == 11
    assert list(session.panel_tools()) == ["inspect_contact_evidence"]
    with pytest.raises(ValueError, match="pending"):
        session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert session.cached_evaluations == 0


def test_glue_requires_enough_model_turns_before_start_and_after_rejection(panel):
    from ligand_opt.openai_api import ModelError
    s,_ = panel
    s.task.codex.max_tool_calls = 7
    with pytest.raises(ModelError,match="tool_call_budget"):
        s.panel_tools()
    assert s.tool_calls == 0
    s.task.codex.max_tool_calls = 8
    assert "get_task_state" in s.panel_tools()
    s.api_usage["attempted_tool_calls"] = 1
    with pytest.raises(ModelError,match="tool_call_budget"):
        s.panel_tools()


@pytest.mark.parametrize("repeated", ["edit", "name", "smiles"])
def test_ambiguous_allowed_panel_rejected_before_any_docking(panel, tmp_path, repeated):
    s, menu = panel
    rows = [menu[0], {**menu[1], repeated: menu[0][repeated]}]
    with pytest.raises(ValueError, match="Repeated eligible"):
        glue.GlueSession(s.task, tmp_path / "ambiguous", "codex", rows)
    assert not (tmp_path / "ambiguous").exists()


def test_panel_assay_must_follow_last_contact_check(panel, monkeypatch):
    s, menu = panel
    monkeypatch.setattr(
        "ligand_opt.session.contact_evidence", lambda t, i, c: {"candidate_id": c["candidate_id"]}
    )
    s.tool("get_task_state", {})
    s.tool("inspect_ligand", {"candidate_id": "initial"})
    s.tool("edit_ligand", dict(parent_id="initial", edits=[r["edit"] for r in menu]))
    for cid in ["c0001", "c0002"]:
        s.tool("evaluate_candidate", {"candidate_id": cid})
    chosen = {"candidate_id": s.best["candidate_id"]}
    s.tool("check_candidate_assay", chosen)
    s.tool("inspect_contact_evidence", chosen)
    with pytest.raises(ValueError, match="check_candidate_assay"):
        s.tool("submit_candidate", chosen)
    assert not s.submitted
    assert set(s.panel_tools()) == {"check_candidate_assay"}
    s.tool("check_candidate_assay", chosen)
    assert set(s.panel_tools()) == {"submit_candidate"}
    assert s.tool("submit_candidate", chosen)["submitted"]["candidate_id"] == chosen["candidate_id"]
