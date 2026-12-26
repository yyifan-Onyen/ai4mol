"""Run independent protein/small-molecule predictors on the baseline and final submission."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path

import gemmi
import yaml

from .benchmark_download import DATA_ROOT
from .chemistry import canonical, molecule
from .data import read_csv
from .models import Task
from .target_references import load_references
from .utils import sha256, source_sha256, utc_now, write_json

EXECUTABLES = {"boltz2": "boltz", "protenix-v2": "protenix", "openfold3": "run_openfold",
               "rosettafold3": "rf3", "esmfold2": "python", "esmfold2-fast": "python"}


def predictor_runtime(backend, executable=None, check_version=True):
    program = executable or EXECUTABLES[backend]
    env_name = "esmfold2" if backend.startswith("esmfold2") else backend
    installed = DATA_ROOT / "tools" / env_name / "bin" / EXECUTABLES[backend]
    if not executable and backend.startswith("esmfold2"):
        program = str(installed) if installed.is_file() else sys.executable
    resolved = shutil.which(str(program))
    if not executable and not resolved and installed.is_file():
        resolved = str(installed)
    info = {"executable": resolved, "package_version": None}
    if resolved and check_version:
        interpreter = Path(resolved)
        if not backend.startswith("esmfold2"):
            interpreter = interpreter.resolve().with_name("python")
        distribution = {"boltz2": "boltz", "protenix-v2": "protenix", "rosettafold3": "rc-foundry",
                        "esmfold2": "esm", "esmfold2-fast": "esm", "openfold3": "openfold3"}[backend]
        if interpreter.is_file():
            version = subprocess.run([str(interpreter), "-c",
                                      "import sys,importlib.metadata as m; print(m.version(sys.argv[1]))",
                                      distribution], capture_output=True, text=True, timeout=10)
            if not version.returncode:
                info["package_version"] = version.stdout.strip()
    return info


def finished_run(run):
    protocol = json.loads((run / "protocol.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    task = Task.model_validate(protocol["task"])
    if summary["status"] != "completed" or summary["task_id"] != task.task_id:
        raise ValueError("Reassessment requires a completed run with the same task ID")
    selected = summary.get("selected_candidate_id")
    if "selected_candidate_id" not in summary and summary.get("best_smiles"):
        # Original policy runs recorded the selected SMILES and score without its ID.
        matches = [r["candidate_id"] for r in read_csv(run / "candidates.csv")
                   if r["status"] == "ok" and r["feasible"] == "True"
                   and r["smiles"] == summary["best_smiles"] and float(r["score"]) == summary["best_score"]]
        selected = matches[0] if len(matches) == 1 else None
    if not selected or not re.fullmatch(r"c[0-9]+", selected):
        raise ValueError("Run has no selected candidate")
    if sha256(task.target.receptor_pdbqt) != protocol["receptor_sha256"]:
        raise ValueError("Receptor has changed since the original run")
    candidates = {"c0000": canonical(task.initial_ligand.smiles)}
    final_smiles = canonical(summary["best_smiles"])
    if selected == "c0000" and candidates[selected] != final_smiles:
        raise ValueError("Conflicting identities for the selected initial candidate")
    candidates[selected] = final_smiles
    for cid, smiles in candidates.items():
        folder = run / "candidates" / cid
        request = json.loads((folder / "request.json").read_text())
        result = json.loads((folder / "docking.json").read_text())
        if result["status"] != "ok" or canonical(request["smiles"]) != smiles:
            raise ValueError(f"Saved docking record does not match {cid}")
    return task, protocol, candidates


def target_chains(task, snapshot, construct_fasta=None):
    if construct_fasta:
        entries = gemmi.read_pir_or_fasta(construct_fasta.read_text())
        records = []
        for entry in entries:
            header = entry.header.split()
            if not header or not re.fullmatch("[A-Za-z0-9]", header[0]):
                raise ValueError("FASTA headers must start with a single receptor chain ID")
            records.append({"author_chains": [header[0]], "construct_sequence": entry.seq.upper()})
    else:
        pdb = snapshot.get("sources", {}).get("pdb", {})
        if pdb.get("status") != "ok":
            raise ValueError("Supply a frozen PDB record or --construct-fasta for the fixed receptor")
        records = pdb["data"]["proteins"]
    observed = {}
    for line in task.target.receptor_pdbqt.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        chain = line[21].strip()
        residues = observed.setdefault(chain, {})
        if line[12:16].strip() == "CA":
            key = (int(line[22:26]), line[26])
            residues[key] = gemmi.find_tabulated_residue(line[17:20].strip()).one_letter_code.upper()
    if construct_fasta:
        if set(observed) == {""} and len(records) == 1:
            observed = {records[0]["author_chains"][0]: observed[""]}
        if set(observed) != {r["author_chains"][0] for r in records}:
            raise ValueError("Construct FASTA records must match the prepared receptor chains")
    chains = {}
    for chain, residues in observed.items():
        matches = [r for r in records if chain in r["author_chains"]]
        if len(matches) != 1 or not re.fullmatch("[A-Za-z0-9]", chain):
            raise ValueError(f"Cannot uniquely map prepared receptor chain {chain!r} to a target construct")
        sequence = matches[0]["construct_sequence"]
        if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
            raise ValueError(f"Unsupported residue in the target construct for chain {chain}")
        # Missing coordinates are common; retain unresolved residues from the same construct.
        deposited = iter(sequence)
        if not residues or not all(residues[pos] in deposited for pos in sorted(residues)):
            raise ValueError(f"Observed residues disagree with the target construct for chain {chain}")
        chains[chain] = sequence
    if not chains:
        raise ValueError("Prepared receptor has no mapped protein chains")
    return chains


def prediction_job(backend, directory, cid, chains, smiles, seed, cache):
    chain_ids = string.ascii_uppercase[::-1] + string.ascii_lowercase + string.digits
    ligand = next((c for c in chain_ids if c not in chains), None)
    if ligand is None:
        raise ValueError("No free chain identifier for the ligand")
    out = directory / "prediction"
    spec = directory / f"{cid}.json"
    if backend == "boltz2":
        spec = spec.with_suffix(".yaml")
        proteins = [{"protein": {"id": c, "sequence": seq, "msa": "empty"}}
                    for c, seq in chains.items()]
        payload = {"version": 1, "sequences": [*proteins, {"ligand": {"id": ligand,
                                                                       "smiles": smiles}}],
                   "properties": [{"affinity": {"binder": ligand}}]}
        spec.write_text(yaml.safe_dump(payload, sort_keys=False))
        args = ["predict", str(spec), "--model", "boltz2", "--cache", str(cache),
                "--out_dir", str(out), "--seed", str(seed), "--no_kernels", "--num_workers", "0"]
    elif backend == "protenix-v2":
        sequences = [{"proteinChain": {"sequence": seq, "count": 1}} for seq in chains.values()]
        sequences.append({"ligand": {"ligand": smiles, "count": 1}})
        write_json(spec, [{"name": cid, "sequences": sequences}])
        args = ["pred", "-i", str(spec), "-o", str(out), "-n", "protenix-v2", "-s", str(seed),
                "--use_msa", "false"]
    elif backend == "openfold3":
        entities = [{"molecule_type": "protein", "chain_ids": [c], "sequence": seq}
                    for c, seq in chains.items()]
        entities.append({"molecule_type": "ligand", "chain_ids": [ligand], "smiles": smiles})
        write_json(spec, {"queries": {cid: {"chains": entities}}})
        runner = directory / "runner.yml"
        runner.write_text(yaml.safe_dump({"experiment_settings": {"seeds": [seed]}}))
        args = ["predict", "--query-json", str(spec), "--output-dir", str(out),
                "--use-msa-server=False", "--use-templates=False", "--runner-yaml", str(runner)]
    elif backend == "rosettafold3":
        components = [{"seq": seq, "chain_id": c} for c, seq in chains.items()]
        components.append({"smiles": smiles, "chain_id": ligand})
        write_json(spec, [{"name": cid, "components": components}])
        args = ["fold", f"inputs={json.dumps(str(spec))}", f"out_dir={json.dumps(str(out))}", f"seed={seed}"]
    else:
        model = "ESMFold2-Fast" if backend == "esmfold2-fast" else "ESMFold2"
        write_json(spec, {"model": f"biohub/{model}", "proteins": chains, "ligand_id": ligand,
                          "smiles": smiles, "seed": seed})
        args = [str(Path(__file__).with_name("esmfold_worker.py")), str(spec), str(out)]
    return spec, args


def prediction_results(backend, folder, cid, smiles):
    patterns = {
        "boltz2": f"**/predictions/{cid}/*_model_*.cif",
        "protenix-v2": "**/predictions/*_sample_*.cif", "openfold3": "**/*_model.cif",
        "rosettafold3": "**/*_model.cif*", "esmfold2": "*.cif", "esmfold2-fast": "*.cif",
    }
    structures = sorted(folder.glob(patterns[backend]))
    if backend == "rosettafold3":
        # RF3 also copies its highest-ranked sample into the parent directory.
        samples = [p for p in structures if "_seed-" in p.name and "_sample-" in p.name]
        structures = samples or structures
    if not structures or any(not f.stat().st_size for f in structures):
        raise ValueError("Predictor returned no nonempty predicted complex")
    elements = Counter(a.GetSymbol() for a in molecule(smiles).GetAtoms() if a.GetAtomicNum() > 1)
    for path in structures:
        structure = gemmi.read_structure(str(path))
        if not len(structure):
            raise ValueError(f"Empty predicted complex: {path.name}")
        residues = [res for chain in structure[0] for res in chain]
        if not any(res.find_atom("CA", "*") for res in residues):
            raise ValueError(f"Predicted complex lacks receptor coordinates: {path.name}")
        if not any(Counter(atom.element.name for atom in res if not atom.element.is_hydrogen)
                   == elements for res in residues if res.het_flag == "H" or res.entity_type == gemmi.EntityType.NonPolymer):
            raise ValueError(f"Predicted complex lacks the expected ligand elements: {path.name}")
    summary_patterns = {"boltz2": ["confidence_*.json", "affinity_*.json"],
                        "protenix-v2": ["*summary_confidence*.json"],
                        "openfold3": ["*_confidences_aggregated.json"],
                        "rosettafold3": ["*_summary_confidences.json"], "esmfold2": ["confidence.json"],
                        "esmfold2-fast": ["confidence.json"]}
    metrics = {}
    for pattern in summary_patterns[backend]:
        for path in sorted(folder.rglob(pattern)):
            data = json.loads(path.read_text())
            metrics[str(path.relative_to(folder))] = {
                k: v for k, v in data.items() if type(v) in (int, float) and math.isfinite(v)}
    if backend == "boltz2" and not any("affinity_pred_value" in row for row in metrics.values()):
        raise ValueError("Boltz-2 did not return the requested affinity prediction")
    return {"structures": [str(f.relative_to(folder)) for f in structures], "metrics": metrics}


def run_predictor(command, directory, environment, timeout):
    with (directory / "predictor.log").open("w") as log, subprocess.Popen(
        command, cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as process:
        try:
            return process.wait(timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # A predictor can launch loader and GPU worker processes in addition to its CLI.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def reassess(run: Path, output: Path, backend: str, references=None, executable=None,
             prepare_only=False, timeout=3600, cache=None, construct_fasta=None):
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    task, protocol, candidates = finished_run(run)
    bundled = run / "target_references.json"
    task.target.references = references or (bundled if bundled.is_file() else task.target.references)
    snapshot = load_references(task)
    if protocol.get("target_references_sha256") and (
        not task.target.references or sha256(task.target.references) != protocol["target_references_sha256"]
    ):
        raise ValueError("Snapshot differs from the original run")
    chains = target_chains(task, snapshot, construct_fasta)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime = predictor_runtime(backend, executable, check_version=not prepare_only)
    program = runtime["executable"] or str(executable or EXECUTABLES[backend])
    dataset = "boltz" if backend == "boltz2" else backend
    cache = (cache or DATA_ROOT / "datasets" / dataset / "prepared").resolve()
    report = {"source_sha256": source_sha256(), "initial_candidate_id": "c0000",
              "selected_candidate_id": next(reversed(candidates)), "cache": str(cache),
              "backend": backend, "runtime": runtime, "run": str(run.resolve()), "task_id": task.task_id,
              "receptor_sha256": protocol["receptor_sha256"],
              "references_sha256": sha256(task.target.references) if task.target.references else None,
              "construct_fasta_sha256": sha256(construct_fasta) if construct_fasta else None,
              "seed": protocol["seed"], "created_at": utc_now(), "mode": "single_sequence_cofold",
              "status": "prepared" if prepare_only else "running", "candidates": {},
              "protein_chains": list(chains), "input_scope": "Fixed target constructs and one small "
              "molecule; no receptor coordinates, pocket restraints, cofactors or MSA supplied."}
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env.pop("AZURE_OPENAI_API_KEY", None)
    if runtime["executable"]:
        binary = Path(runtime["executable"])
        bin_dir = binary.parent if backend.startswith("esmfold2") else binary.resolve().parent
        env["PATH"] = os.pathsep.join([str(bin_dir), env.get("PATH", "")])
    env.update(HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
               PROTENIX_ROOT_DIR=str(cache), OPENFOLD_CACHE=str(cache), XDG_CACHE_HOME=str(cache))
    if backend == "protenix-v2":
        env.setdefault("LAYERNORM_TYPE", "torch")
    if backend == "rosettafold3":
        # Some host applications use DEBUG for log namespaces. Foundry expects a boolean.
        if env.get("DEBUG", "").lower() not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            env.pop("DEBUG", None)
        locations = [str(cache), *filter(None, env.get("FOUNDRY_CHECKPOINT_DIRS", "").split(os.pathsep))]
        env["FOUNDRY_CHECKPOINT_DIRS"] = os.pathsep.join(locations)
    try:
        for cid, smiles in candidates.items():
            directory = output / cid
            directory.mkdir()
            spec, args = prediction_job(backend, directory, cid, chains, smiles, protocol["seed"], cache)
            command = [program, *args]
            row = {"smiles": smiles, "input": spec.name, "sha256": sha256(spec),
                   "command": command, "status": "prepared"}
            report["candidates"][cid] = row
            write_json(output / "reassessment.json", report)
            if prepare_only:
                continue
            if not runtime["executable"]:
                raise ValueError(f"Missing executable {program}; configure --executable")
            cache.mkdir(parents=True, exist_ok=True)
            row["status"] = "running"
            write_json(output / "reassessment.json", report)
            code = run_predictor(command, directory, env, timeout)
            if code:
                raise ValueError(f"{backend} exited {code}; see {directory / 'predictor.log'}")
            row.update(prediction_results(backend, directory / "prediction", cid, smiles), status="completed")
        report["status"] = "prepared" if prepare_only else "completed"
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        report.update(status="failed", error=str(exc))
        if cid in report["candidates"]:
            report["candidates"][cid]["status"] = "failed"
    write_json(output / "reassessment.json", report)
    return report
