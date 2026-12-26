from pathlib import Path

import pytest


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_rsi_stability
    import verify_rsi_export

    return audit_rsi_stability, verify_rsi_export


def test_panel_keys_only_depend_on_previously_locked_selection(tools):
    study, _ = tools
    seeds = study.seeds("0" * 64)
    assert len(set(seeds)) == 16 and seeds == study.seeds("0" * 64)
    assert set(seeds).isdisjoint(study.seeds("1" * 64))
    assert all(10**6 <= s < 101_000_000 for s in seeds)


def test_no_missing_seed_is_counted_as_pass_or_dropped_from_denominator(tools):
    study, _ = tools
    panel = [
        dict(seed=i, gain=None, baseline_rmsd_A=None, candidate_rmsd_A=None) for i in range(16)
    ]
    assert study.summarize(panel)["median"] is None
    panel[0].update(gain=0.5, baseline_rmsd_A=2, candidate_rmsd_A=2)
    panel[1].update(gain=-0.6, baseline_rmsd_A=1, candidate_rmsd_A=3)
    result = study.summarize(panel)
    assert (result["total"], result["valid"], result["passed"], result["missing"]) == (16, 2, 1, 14)
    assert result["median"] == pytest.approx(-0.05)
    assert [result[k] for k in ("both_near", "baseline_near", "candidate_near")] == [1, 2, 1]
    for invalid in [panel[:-1], panel[:-1] + [panel[0]]]:
        with pytest.raises(ValueError, match="Incomplete seed panel"):
            study.summarize(invalid)


def test_offline_inventory_detects_corruption_duplicate_and_link(tmp_path, tools):
    _, check = tools
    p = tmp_path / "input file.json"
    p.write_bytes(b"{}")
    line = check.sha(p.read_bytes()) + "  " + p.name + "\n"
    manifest = tmp_path / "SHA256SUMS.txt"
    manifest.write_text(line)
    assert check.inventory(tmp_path) == 1
    p.write_bytes(b"[]")
    with pytest.raises(ValueError, match="input file"):
        check.inventory(tmp_path)
    manifest.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        check.inventory(tmp_path)
    manifest.write_text(line)
    p.unlink()
    with pytest.raises(ValueError, match="missing inventory"):
        check.inventory(tmp_path)
    p.symlink_to(manifest)
    with pytest.raises(ValueError, match="symbolic link"):
        check.inventory(tmp_path)


def test_rehashed_event_must_match_journal_head(tmp_path, tools):
    import json

    _, check = tools
    event = dict(seq=1, previous=None, run_id="job", action="inspect")
    head = check.digest(event)
    record = dict(
        run=dict(id="job", last_seq=1, status="completed", last_hash=head),
        events=[dict(event, sha256=head)],
    )
    p = tmp_path / "studio-events.json"
    p.write_text(json.dumps(record))
    assert check.events(tmp_path)["events"] == 1
    record["events"][0]["action"] = "submit"
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="event 1"):
        check.events(tmp_path)
    record["events"][0]["sha256"] = check.digest(dict(event, action="submit"))
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="last event"):
        check.events(tmp_path)
