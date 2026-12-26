"""Keep policy deployment independent of post-selection results and model access."""

import zipfile
from pathlib import Path

import pytest

from ligand_opt.edit_policy import load_policy, make_policy
from ligand_opt.rsi_study import aggregate
from ligand_opt.utils import sha256, write_json


def release(path, *, choice=1, publish=1, wrong_scope=False, missing=False):
    split = "d" * 64
    arms = list(range(5))
    protocol = dict(format="rsi-paired-study-2", waves=2, arms=arms, split_sha256=split)
    policies = [make_policy(split)]
    for v in arms[1:]:
        policies.append(make_policy(split, v, policies[-1]["sha256"]))
    source = path / "rolling"
    write_json(source / "protocol.json", protocol)
    totals, rows = {}, []
    for version, policy in enumerate(policies):
        write_json(source / f"policies/v{version}.json", policy)
        passed = version == 1
        row = dict(
            task_id="test",
            dataset="molgenbench",
            target="fixture",
            split="reserved" if wrong_scope and passed else "validation",
            version=version,
            policy=policy["sha256"],
            submissions=1,
            baseline_returned=False,
            passed=passed,
            search_pass=True,
            valid_edits=4,
            proposals=4,
            search_cost=5,
            review_cost=6,
            calls=12,
            tool_errors=0,
            cached_evaluations=0,
            api_requests=0,
            status="completed",
            worst=float(passed),
            search_delta=1.0,
            trials=[float(passed)] * 3,
        )
        rows.append(row)
        totals[str(version)] = {"molgenbench": aggregate([row])}
    write_json(source / "validation.json", dict(rows=rows, totals=totals))
    history = []
    current = 0
    for version in arms[1:]:
        history.append(dict(incumbent=current, challenger=version, advance=version == choice))
        if version == choice:
            current = version
    write_json(
        source / "selection.json",
        dict(
            history=history,
            selected=choice,
            validation_sha256=sha256(source / "validation.json"),
            policy=policies[choice]["sha256"],
            policy_hashes=[p["sha256"] for p in policies],
        ),
    )
    # No reserve table, labels or executable content are needed to verify promotion.
    out = path / "release"
    write_json(out / "policy.json", policies[publish])
    with zipfile.ZipFile(out / "traces.zip", "w") as z:
        for item in source.rglob("*.json"):
            if missing and item.name == "v2.json":
                continue
            z.write(item, item.relative_to(path))
    downloads = {n: sha256(out / n) for n in ["policy.json", "traces.zip"]}
    write_json(
        out / "studio.json",
        dict(
            format="ligopt-rsi-report-1",
            downloads=downloads,
            bindings={p.name: sha256(p) for p in source.glob("*.json")},
        ),
    )
    write_json(out / "manifest.json", {**downloads, "studio.json": sha256(out / "studio.json")})
    return out


def test_portable_selection_uses_only_validation(tmp_path):
    out = release(tmp_path)
    assert load_policy(out)["generation"] == 1
    assert load_policy(out) == load_policy(out / "policy.json")
    with (out / "traces.zip").open("ab") as archive:
        archive.write(b"later changes")
    with pytest.raises(ValueError, match="Mismatched"):
        load_policy(out)


@pytest.mark.parametrize(
    "changes",
    [dict(choice=0, publish=0), dict(publish=2), dict(wrong_scope=True), dict(missing=True)],
)
def test_reject_modified_cohorts_history_or_replaced_weights(tmp_path, changes):
    out = release(tmp_path, **changes)
    with pytest.raises(ValueError):
        load_policy(out)


def test_bad_release_fails_before_output_or_provider(task, tmp_path, monkeypatch):
    from ligand_opt.runner import run_task

    monkeypatch.setattr("ligand_opt.openai_api.client", lambda: pytest.fail("unneeded client"))
    out = release(tmp_path, publish=3)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="differs"):
        run_task(task, output, "codex", edit_policy=out)
    assert not output.exists()


def test_local_feedback_does_not_see_later_seeds_or_failed_dockings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from refine_rsi_abl1 import credit, nominate

    assert credit([-10, -12], [-11, -11.75]) == -0.25
    assert credit([-10, -12], [-9, None]) is None
    assert credit([-10, -12], [-14, -14]) == 1
    with pytest.raises(ValueError):
        credit([-10, -12], [-9, -10, -12])

    def scores(a, b, c, d):
        return {
            k: {"score": v}
            for k, v in zip(
                ("primary", "second", "stability1", "stability2"), (a, b, c, d), strict=True
            )
        }

    states = {
        "c0000": scores(-10, -12, -11, -12),
        "x": scores(-12, -12.498, -13, -12.75),
        "y": scores(-11, -12.5, -12, -11),
    }
    with pytest.raises(ValueError, match="Ineligible"):
        nominate(["x"], states, {"x": "A"}, 0.5)
    assert nominate(["y"], states, {"y": "B"}, 0.5)["selected"] == "y"
    states["y"]["trial1"] = {"score": -13}
    with pytest.raises(ValueError, match="post-lock"):
        nominate(["y"], states, {"y": "B"}, 0.5)
