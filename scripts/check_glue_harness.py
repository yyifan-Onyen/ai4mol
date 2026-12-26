"""Exercise alternative CRBN panel orderings and invalid calls with archived, exact workers only."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import httpx
from jsonschema import Draft202012Validator

from ligand_opt import glue, glue_run, openai_api
from ligand_opt.molecular_audit import audit_search
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, write_json


def library(archives, info):
    names = {}
    workers = {}
    menus = []
    originals = []
    for src in archives:
        menu = read(src / "prescreen.json")
        panel = src / "panel"
        summary, entries = glue_run.checked_panel(panel, menu, info)
        proof = audit_search(panel)
        originals.append(
            dict(
                tool_sha256=proof["tool_calls_sha256"],
                method=summary["method"],
                calls=proof["calls"],
                controls=sorted(set(glue.CONTROLS) & {r["name"] for r in entries.values()}),
            )
        )
        menus.append(menu)
        for cid, row in entries.items():
            root = panel / "candidates" / cid
            request = read(root / "request.json")
            name = row["name"]
            if cid != "c0000":
                if name in names and names[name] != row:
                    raise ValueError("Structure menu differs between panels")
                names[name] = row
            s = request["smiles"]
            if s in workers:
                saved = workers[s]
                if (
                    request != read(saved / "request.json")
                    or read(root / "docking.json")["score"] != read(saved / "docking.json")["score"]
                ):
                    raise ValueError("Unpaired archive workers")
            workers[s] = root
    if not all(menu == menus[0] for menu in menus):
        raise ValueError("Different pre-screens")
    return menus[0], names, workers, originals


def scenario(index, names):
    controls = list(glue.CONTROLS)
    if index == 0:
        extensions = ["Cl@24", "CN@24", "OMe@19", "CN@18"]
        return [*controls, *extensions]
    extras = sorted(k for k, r in names.items() if k not in controls and r["site"] != 24)
    rotation = index % len(extras)
    other = (extras[rotation:] + extras[:rotation])[:3]
    controls = controls[index:] + controls[:index]
    if index % 2:
        controls[2:] = reversed(controls[2:])
    last = ["CN@24" if index % 2 else "Cl@24", other[2]]
    if index % 2:
        last.reverse()
    return controls + other[:2] + last


def run_case(data, folder, menu, names, workers, info, index, *, early=False):
    sequence = scenario(index, names)
    sent = []
    evaluated = []
    used = []
    commits = []
    rejected = []
    attempted = set()

    def frozen(smiles, task, directory, seed):
        path = workers[smiles]
        assert smiles not in used and directory.parent.name == "candidates"
        req = read(path / "request.json")
        assert req == dict(smiles=smiles, seed=seed + 1, task=task.model_dump(mode="json"))
        used.append(smiles)
        shutil.copytree(path, directory)
        result = dict(read(path / "docking.json"), pose_sdf=str(directory / "best.sdf"))
        write_json(directory / "docking.json", result)
        return result

    def response(self, request):
        assert (
            request.method == "POST"
            and str(request.url) == "https://api.openai.com/v1/chat/completions"
        )
        assert request.headers["authorization"] == "Bearer offline-no-credential"
        wire = json.loads(request.content)
        assert (
            wire["model"] == openai_api.MODEL
            and not wire["parallel_tool_calls"]
            and wire["tool_choice"] == "required"
        )
        (fn,) = [r["function"] for r in wire["tools"]]
        assert fn["strict"]
        name = fn["name"]
        fields = fn["parameters"]["properties"]
        args = {}
        fault = None
        if name == "edit_ligand":
            count = fields["edits"]["minItems"]
            assert fields["edits"]["maxItems"] == count == 2
            start = len(commits)
            batch = sequence[start : start + count]
            rows = [names[n]["edit"].copy() for n in batch]
            args = dict(parent_id="c0000", edits=rows)
            if early:
                name = "submit_candidate"
                args = {"candidate_id": "c0000"}
                fault = "premature"
            elif index and start not in attempted:
                if start == 0:
                    fault = "invalid_site"
                    rows[0]["atom_index"] = 9999
                elif start == 2:
                    fault = "duplicate_in_batch"
                    rows[1] = dict(rows[0], rationale="unrelated wording")
                elif start == 8:
                    fault = "omit_required_map24"
                    other = [
                        k
                        for k in names
                        if k not in commits and k not in glue.CONTROLS and names[k]["site"] != 24
                    ]
                    args["edits"] = [names[k]["edit"] for k in other[:2]]
            attempted.add(start)
            if not fault:
                commits.extend(batch)
        elif "candidate_id" in fields:
            choices = fields["candidate_id"]["enum"]
            args = dict(candidate_id=choices[-1 if index % 2 else 0])
            if name == "evaluate_candidate":
                if index and len(evaluated) == 1 and "previous" not in attempted:
                    attempted.add("previous")
                    fault = "repeat_evaluation"
                    args["candidate_id"] = evaluated[0]
                else:
                    evaluated.append(args["candidate_id"])
            if name == "submit_candidate":
                assert len(evaluated) == 10 and len(commits) == 10 and len(used) == 11
                assert len(sent) - len(rejected) == 19
        if fault:
            rejected.append(fault)
        else:
            Draft202012Validator(fn["parameters"]).validate(args)
        sent.append(
            dict(
                offered=fn["name"],
                proposed=name,
                injection=fault,
                request_bytes=len(request.content),
            )
        )
        serial = len(sent)
        reply = dict(
            id=f"fixture-call-{index}-{serial}",
            type="function",
            function=dict(name=name, arguments=json.dumps(args)),
        )
        return httpx.Response(
            200,
            json=dict(
                id=f"fixture-response-{index}-{serial}",
                model=openai_api.MODEL,
                object="chat.completion",
                created=1,
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(role="assistant", content=None, tool_calls=[reply]),
                    )
                ],
                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            ),
        )

    with (
        patch.dict(os.environ, OPENAI_API_KEY="offline-no-credential"),
        patch.object(httpx.HTTPTransport, "handle_request", response),
        patch.object(glue, "dock", frozen),
        patch(
            "socket.socket.connect", side_effect=AssertionError("Offline test attempted network")
        ),
    ):
        if early:
            try:
                glue.run_panel(data, folder, menu, openai_api.MODEL)
            except openai_api.ModelError as exc:
                assert "unregistered_tool" in str(exc)
            else:
                raise AssertionError("Accepted an out-of-turn submission")
            summary = read(folder / "summary.json")
            assert summary["status"] == "failed" and not summary["selected_candidate_id"]
            assert summary["proposals"] == 0 and len(used) == 1 and len(sent) == 3
            return dict(
                expected_stop="unregistered_tool", turns=len(sent), submitted=False, committed=0
            )
        summary = glue.run_panel(data, folder, menu, openai_api.MODEL)
    proof = audit_search(folder)
    _, entries = glue_run.checked_panel(folder, menu, info)
    turns = lines(folder / "model_turns.jsonl")
    assert all(
        (e["status"] == "rejected") == bool(r["injection"])
        for e, r in zip(turns, sent, strict=True)
    )
    assert proof["calls"] == 20 and not proof["tool_errors"]
    assert summary["api_usage"]["rejected_calls"] == len(rejected) == (4 if index else 0)
    assert proof["verified_model_turns"] == 20 + len(rejected)
    assert not summary["operations"]["cached_evaluations"]
    assert len(set(evaluated)) == len(set(commits)) == len(set(used)) - 1 == 10
    assert set(commits[:6]) == set(glue.CONTROLS)
    assert any(names[k]["site"] == 24 for k in commits[6:])
    assert [entries[f"c{i:04d}"]["name"] for i in range(1, 11)] == sequence
    write_json(folder / "fixture.json", sent)
    return dict(
        order=sequence,
        controls=6,
        retained=proof["submitted"],
        calls=proof["calls"],
        turns=len(sent),
        injected=rejected,
        tool_errors=proof["tool_errors"],
        worker_count=len(used),
        tool_sha256=proof["tool_calls_sha256"],
        request_bytes=sum(s["request_bytes"] for s in sent),
    )


def check(data, archives, output):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    output.mkdir(exist_ok=False, parents=True)
    info = glue_run.verified_inputs(data)
    menu, names, workers, originals = library(archives, info)
    rows = []
    for idx in range(6):
        row = run_case(data, output / f"case-{idx}", menu, names, workers, info, idx)
        print(idx, row["calls"], row["injected"], row["retained"], flush=True)
        rows.append(row)
    stop = run_case(data, output / "early", menu, names, workers, info, 0, early=True)
    result = dict(
        mode="Offline SDK transport fixtures with real FastMCP and archived CRBN-only docking workers",
        inputs=[sha256(a / "inputs.json") for a in archives],
        originals=originals,
        runs=rows,
        early=stop,
        api_requests_sent=0,
        new_dockings=0,
    )
    write_json(output / "results.json", result)
    print("PASS", len(rows), "complete paths and an early-stop test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.data.resolve(), [f.resolve() for f in args.archives], args.output.resolve())
