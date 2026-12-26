"""Unrestrained OpenFold3 check, with per-ligand identities independent of panel IDs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from collections import Counter

import gemmi
from scipy.spatial import cKDTree

from .glue_geometry import geometry_metrics, points, xyz
from .glue_inputs import sequence
from .glue_predict import _checkpoint
from .glue_runtime import limited_command
from .utils import sha256, utc_now, write_json

SEED = 2026
SAMPLES = 5


def atom_labels(mol):
    counts = Counter()
    labels = []
    for atom in mol.GetAtoms():
        element = atom.GetSymbol().upper()
        counts[element] += 1
        labels.append(element + str(counts[element]))
    return labels


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _alignments(msa, info):
    files = {}
    for source in ("uniref", "bfd.mgnify30.metaeuk30.smag30", "pair"):
        paths = list(msa.glob(f"*tmp*/{source}.a3m"))
        if len(paths) != 1:
            raise ValueError(f"Need one ColabFold alignment for {source} in {msa}")
        files[source] = paths[0].read_bytes().split(b"\0")
    result = {}
    for i, chain in enumerate("AT"):
        seq = info["sequences"][chain]
        parts = []
        for blocks in files.values():
            lines = blocks[i].decode().splitlines()
            if (
                len(lines) < 2
                or lines[1] != seq
                or len(lines) % 2
                or any(not line.startswith(">") for line in lines[::2])
                or any(sum(not c.islower() for c in line) != len(seq) for line in lines[1::2])
            ):
                raise ValueError(f"Incorrect alignment for {chain}")
            parts.append(lines)
        for kind, entries in (("main", parts[0] + parts[1][2:]), ("paired", parts[2])):
            result[f"{chain}/colabfold_{kind}.a3m"] = "\n".join(entries) + "\n"
    return result


def _manifest(folder, names):
    files = {}
    for name in names:
        directory = folder / "predictions" / name / f"seed_{SEED}"
        for n in range(1, SAMPLES + 1):
            for suffix in ("model.cif", "confidences_aggregated.json"):
                f = directory / f"{name}_seed_{SEED}_sample_{n}_{suffix}"
                if not f.is_file() or not f.stat().st_size:
                    raise ValueError(f"Incomplete OpenFold3 output: {f}")
                files[str(f.relative_to(folder))] = sha256(f)
    return files


def _run(folder, binary, cache, todo, inputs):
    chains = [
        dict(
            molecule_type="protein",
            chain_ids=[k],
            sequence=seq,
            main_msa_file_paths=[str(folder / k / "colabfold_main.a3m")],
            paired_msa_file_paths=[str(folder / k / "colabfold_paired.a3m")],
        )
        for k, seq in inputs.items()
    ]
    queries = {}
    for name, smi in todo.items():
        ligand = (
            [dict(molecule_type="ligand", chain_ids=["L"], smiles=smi, ligand_name="LIG")]
            if smi
            else []
        )
        queries[name] = {"chains": chains + ligand}
    query = folder / "queries.json"
    runner = folder / "runner.yml"
    write_json(query, {"queries": queries})
    runner.write_text(f"experiment_settings:\n  seeds: [{SEED}]\n")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "CODEX_API_KEY")
    }
    env.update(
        CC="/usr/bin/gcc",
        CXX="/usr/bin/g++",
        PATH=f"{binary.parent}:{env['PATH']}",
        XDG_CACHE_HOME=str(cache),
        HF_HOME=str(cache / "hf"),
        TORCH_HOME=str(cache / "torch"),
        OPENFOLD_CACHE=str(cache),
        MPLCONFIGDIR=str(cache / "mpl"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        OMP_NUM_THREADS="4",
        CUDA_VISIBLE_DEVICES=env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
    )
    cmd = [
        str(binary),
        "predict",
        "--query-json",
        str(query),
        "--output-dir",
        str(folder / "predictions"),
        "--use-msa-server=False",
        "--use-templates=False",
        "--runner-yaml",
        str(runner),
    ]
    log = folder / "predict.log"
    if env.get("LIGOPT_TORCH_MEMORY_MIB"):
        cmd = limited_command(cmd, env)
        write_json(folder / "resources.json", dict(command=cmd, torch_mib=int(env["LIGOPT_TORCH_MEMORY_MIB"])))
    with log.open("w") as stream:
        done = subprocess.run(
            cmd, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=7200
        )
    if done.returncode:
        raise RuntimeError(f"OpenFold3 failed, see {log}")


def _configuration(root, info, rows):
    data = root / "datasets/crbn_yy1"
    cache = root / "datasets/openfold3/prepared"
    runtime = root / "tools/openfold3"
    binary = runtime / "bin/run_openfold"
    weights = json.loads((cache / "weights-provenance.json").read_text())
    checkpoint = cache / weights["file"]
    stat = checkpoint.stat()
    if _checkpoint(checkpoint, (stat.st_ino, stat.st_size, stat.st_mtime_ns)) != weights["sha256"]:
        raise ValueError("OpenFold3 checkpoint mismatch")
    alignments = _alignments(data / "raw/msa", info)
    inputs = {k: info["sequences"][k] for k in "AT"}
    protocol = dict(
        seed=SEED,
        samples=SAMPLES,
        templates=False,
        msa_server=False,
        sequences=inputs,
        msa={n: hashlib.sha256(s.encode()).hexdigest() for n, s in alignments.items()},
        weight=weights["sha256"],
        runtime=sha256(binary),
        version=sorted(
            p.name for p in runtime.glob("lib/python*/site-packages/openfold3-*.dist-info")
        ),
    )
    names = {r["candidate_id"]: "mol" + _digest(r["smiles"])[:20] for r in rows}
    queries = {names[r["candidate_id"]]: r["smiles"] for r in rows}
    queries["apo"] = None
    names["apo"] = "apo"
    folder = data / "prepared/openfold3" / _digest(protocol)
    return folder, protocol, queries, names, cache, binary, alignments, inputs


def _missing(folder, queries):
    missing = {}
    for name, smiles in queries.items():
        marker = folder / f"{name}.json"
        if not marker.exists():
            missing[name] = smiles
        elif json.loads(marker.read_text()) != {"smiles": smiles, "files": _manifest(folder, [name])}:
            raise ValueError(f"Changed OpenFold3 cache for {name}")
    return missing


def cached_predictions(root, info, rows):
    """Read-only inventory. Include the ligand-free control and validate its files too."""
    from contextlib import nullcontext

    folder, protocol, queries, names, *_ = _configuration(root, info, rows)
    path = folder / ".lock"
    with path.open("r") if path.exists() else nullcontext() as handle:
        if handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for name, checksum in protocol["msa"].items():
            msa = folder / name
            if msa.exists() and sha256(msa) != checksum:
                raise ValueError("Changed OpenFold3 MSA")
        missing = _missing(folder, queries)
        return {cid: name not in missing for cid, name in names.items()}


def predictions(root, info, rows, output, *, include_apo=True, read_only=False):
    folder, protocol, queries, names, cache, binary, alignments, inputs = _configuration(root, info, rows)
    if not include_apo:
        queries.pop("apo")
        names.pop("apo")
    if read_only:
        with (folder / ".lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            if _missing(folder,queries) or any(sha256(folder / n) != h for n,h in protocol["msa"].items()):
                raise ValueError("Missing or changed OpenFold3 inputs")
            write_json(output / "openfold3/protocol.json",
                       dict(**protocol, folder=folder, names=names, generated=[], files=_manifest(folder,queries)))
        return {cid: folder / "predictions" / name / f"seed_{SEED}" for cid, name in names.items()}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, content in alignments.items():
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_text(content)
            if sha256(path) != protocol["msa"][name]:
                raise ValueError("Changed OpenFold3 MSA")
        write_json(folder / "protocol.json", protocol)
        todo = _missing(folder, queries)
        for name in todo:
            orphan = folder / "predictions" / name
            if orphan.exists():
                orphan.rename(orphan.with_name(f"{name}.partial-{utc_now()}"))
        if todo:
            _run(folder, binary, cache, todo, inputs)
            for name, smi in todo.items():
                marker = folder / f"{name}.json"
                temp = marker.with_suffix(".part")
                write_json(temp, {"smiles": smi, "files": _manifest(folder, [name])})
                temp.replace(marker)
        manifest = _manifest(folder, queries)
        write_json(
            output / "openfold3/protocol.json",
            dict(**protocol, folder=folder, names=names, generated=list(todo), files=manifest),
        )
    return {cid: folder / "predictions" / name / f"seed_{SEED}" for cid, name in names.items()}


def assess(root, info, rows, output):
    paths = predictions(root, info, rows, output)
    results = {}
    for row in [*rows, {"candidate_id": "apo", "smiles": None, "site": None, "name": "apo"}]:
        cid = row["candidate_id"]
        samples = []
        for f in sorted(paths[cid].glob("*_model.cif")):
            model = gemmi.read_structure(str(f))[0]
            if any(sequence(model[k]) != info["sequences"][k] for k in "AT"):
                raise ValueError("OpenFold3 sequence mismatch")
            zf = xyz(points([r for r in model["T"] if 325 <= r.seqid.num <= 347]))
            distance = cKDTree(xyz(points(model["A"]))).query(zf)[0].min()
            conf = json.loads(
                f.with_name(
                    f.name.replace("_model.cif", "_confidences_aggregated.json")
                ).read_text()
            )
            stats = (
                geometry_metrics(
                    f,
                    root / "datasets/crbn_yy1",
                    info,
                    row["smiles"],
                    row["site"],
                    naming=atom_labels,
                )
                if row["smiles"]
                else {"model": f.name}
            )
            samples.append(
                dict(
                    **stats,
                    sha256=sha256(f),
                    iptm=conf["iptm"],
                    zf2_to_CRBN_min_A=round(float(distance), 4),
                )
            )
        if len(samples) != SAMPLES:
            raise ValueError("Incomplete OpenFold3 ensemble")
        hits = (
            sum(s["geometry_ok"] and s["added_within_A"]["4.0"] for s in samples)
            if row["site"]
            else None
        )
        results[cid] = dict(
            name=row["name"],
            smiles=row["smiles"],
            samples=samples,
            valid_contacts=hits,
            zf2_at_crbn=sum(s["zf2_to_CRBN_min_A"] <= 4 for s in samples),
        )
    write_json(output / "openfold3/results.json", results)
    return results
