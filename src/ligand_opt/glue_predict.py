"""Seeded Boltz-2 ternary predictions for the 7U8F/YY1 project."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import yaml

from .chemistry import canonical
from .glue_runtime import limited_command
from .reassessment import predictor_runtime
from .utils import sha256, utc_now, write_json

SEEDS = (17, 101)
SAMPLES = 3


class PredictionMemoryError(RuntimeError):
    """The prediction process reported an allocation failure."""


@lru_cache(maxsize=2)
def _checkpoint(path, stat_identity):
    # Avoid rereading a 2.3 GB checkpoint for each seed. A changed file gets a new key.
    return sha256(path)


def spec(data: Path, smiles: str | None, *, blind=False) -> dict:
    """A is the resolved CRBN construct. T is full length and unrestrained."""
    info = json.loads((data / "prepared/inputs.json").read_text())
    chains = [
        {
            "protein": {
                "id": chain,
                "sequence": info["sequences"][chain],
                "msa": str(data / f"raw/msa/{chain}.csv"),
            }
        }
        for chain in ("A", "T")
    ]
    base = {
        "version": 1,
        "sequences": chains,
        "templates": [
            {"cif": str(data / "prepared/crbn.cif"), "chain_id": "A", "template_id": "A"}
        ],
    }
    if blind:
        # Matched control: keep both sequences and alignments but give no structural hints.
        if smiles is not None:
            chains.append({"ligand": {"id": "L", "smiles": canonical(smiles)}})
        return {"version": 1, "sequences": chains}
    if smiles is None:
        # Negative control has no small molecule and no pocket bias.
        return base
    return {
        **base,
        "sequences": [*chains, {"ligand": {"id": "L", "smiles": canonical(smiles)}}],
        "constraints": [
            {
                "pocket": {
                    "binder": "L",
                    "max_distance": 6.0,
                    "force": False,
                    "contacts": [["A", i] for i in info["pocket_indices"]],
                }
            }
        ],
    }


def predict(
    data: Path,
    smiles: str | None,
    seed: int,
    cache: Path,
    work: Path,
    *,
    accelerator: str = "gpu",
    blind=False,
) -> Path:
    """Never count a partial or changed prediction as a complete ensemble."""
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".predict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _predict(data, smiles, seed, cache, work, accelerator, blind=blind)


def cached_prediction(data, smiles, seed, cache, work, *, accelerator="gpu", blind=False):
    """Verify an existing prediction or report a miss. Never create jobs or repair a cache."""
    lock = work / ".predict.lock"
    if not lock.is_file():
        return _predict(
            data, smiles, seed, cache, work, accelerator, inspect_only=True, blind=blind
        )
    with lock.open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _predict(
            data, smiles, seed, cache, work, accelerator, inspect_only=True, blind=blind
        )


def _predict(data, smiles, seed, cache, work, accelerator, *, inspect_only=False, blind=False):
    request = spec(data, smiles, blind=blind)
    sibling = Path(sys.executable).parent / "boltz"
    runtime = predictor_runtime("boltz2", sibling if sibling.is_file() else None)
    if not runtime["executable"]:
        raise RuntimeError("boltz executable unavailable")
    files = [data / "prepared/crbn.cif", data / "raw/msa/A.csv", data / "raw/msa/T.csv"]
    weights = cache / "boltz2_conf.ckpt"
    stat = weights.stat()
    hashes = {str(p): sha256(p) for p in files}
    hashes[str(weights)] = _checkpoint(weights, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
    args = [
        "--model",
        "boltz2",
        "--cache",
        str(cache),
        "--accelerator",
        accelerator,
        "--devices",
        "1",
        "--seed",
        str(seed),
        "--diffusion_samples",
        str(SAMPLES),
        "--max_parallel_samples",
        "1",
        "--recycling_steps",
        "3",
        "--sampling_steps",
        "200",
        "--num_workers",
        "0",
        "--no_kernels",
        "--write_full_pae",
    ]
    payload = {"input": request, "runtime": runtime, "args": args, "sha256": hashes}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    folder = work / key
    marker = folder / "complete.json"
    predictions = folder / "boltz_results_complex/predictions/complex"
    expected = [
        predictions / f"{prefix}complex_model_{i}.{ext}"
        for i in range(SAMPLES)
        for prefix, ext in (("", "cif"), ("confidence_", "json"), ("pae_", "npz"))
    ]
    if marker.is_file():
        saved = json.loads((folder / "request.json").read_text())
        if (
            any(saved[k] != value for k, value in payload.items())
            or yaml.safe_load((folder / "complex.yaml").read_text()) != request
        ):
            raise ValueError("Changed request in Boltz-2 cache")
        if json.loads(marker.read_text()) != {p.name: sha256(p) for p in expected}:
            raise ValueError(f"Changed prediction files at {predictions}")
        return predictions
    if inspect_only:
        return None
    if folder.exists():
        # Boltz skips existing folders, even when the previous prediction was incomplete.
        folder.rename(work / f"{key}.partial-{utc_now()}")
    folder.mkdir()
    path = folder / "complex.yaml"
    path.write_text(yaml.safe_dump(request, sort_keys=False))
    cmd = [runtime["executable"], "predict", str(path), "--out_dir", str(folder), *args]
    write_json(folder / "request.json", {**payload, "command": cmd, "started": utc_now()})
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"OPENAI_API_KEY", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY"}
    }
    env.update(
        XDG_CACHE_HOME=str(cache),
        TORCH_HOME=str(cache / "torch"),
        MPLCONFIGDIR=str(cache / "matplotlib"),
        PYTHONHASHSEED=str(seed),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="4",
    )
    if accelerator == "gpu" and env.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0]
    if accelerator == "gpu" and env.get("LIGOPT_TORCH_MEMORY_MIB"):
        cmd = limited_command(cmd, env)
        write_json(
            folder / "resources.json",
            dict(command=cmd, torch_mib=int(env["LIGOPT_TORCH_MEMORY_MIB"])),
        )
    for attempt in range(2):
        log = folder / f"predict{'.retry' if attempt else ''}.log"
        with log.open("w") as stream:
            proc = subprocess.run(
                cmd, cwd=folder, env=env, timeout=7200, stdout=stream, stderr=subprocess.STDOUT
            )
        if not proc.returncode and all(p.is_file() and p.stat().st_size for p in expected):
            break
        output = log.read_text(errors="replace")
        if "out of memory" in output.lower():
            raise PredictionMemoryError(f"Insufficient GPU memory. Inspect {log}")
        if attempt or "CUSOLVER_STATUS_INTERNAL_ERROR" not in output:
            raise RuntimeError(f"Incomplete Boltz-2 prediction. Inspect {log}")
        if predictions.exists():
            shutil.move(str(predictions), folder / "partial_predictions")
    temp = marker.with_suffix(".part")
    write_json(temp, {p.name: sha256(p) for p in expected})
    temp.replace(marker)
    return predictions
