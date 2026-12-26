"""Isolated, exact-input reuse for paired local comparisons. Never expose the cache to a policy."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import docking
from .edit_policy import digest
from .utils import sha256, versions, write_json


class PairedDocking:
    """Charge every arm one evaluation per call, even when a deterministic result is shared."""

    def __init__(self, root: Path, task, *, create=True):
        self.root = root
        if create:
            root.mkdir(parents=True, exist_ok=True)
        self.receipts = []
        self.assets = dict(
            receptor=sha256(task.target.receptor_pdbqt),
            reference=sha256(task.initial_ligand.reference_sdf)
            if task.initial_ligand.reference_sdf
            else None,
            tools={k: v for k, v in versions().items() if k in {"rdkit", "vina", "meeko"}},
            code={
                k: sha256(Path(__file__).with_name(k + ".py"))
                for k in ("models", "docking", "chemistry")
            },
        )

    def __call__(self, smiles, task, directory, seed):
        request = dict(smiles=smiles, seed=seed % 2147483646 + 1, task=task.model_dump(mode="json"))
        key = digest([self.assets, request])
        cache = self.root / key
        if directory.exists():
            raise ValueError("Refuse to replace existing docking folder")
        with (self.root / (key + ".lock")).open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            reused = cache.exists()
            if not reused:
                with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                    part = Path(tmp) / "worker"
                    result = docking.dock(smiles, task, part, seed)
                    if result.get("status") == "ok" and not all(
                        (part / name).is_file()
                        for name in (
                            "best.sdf",
                            "poses.sdf",
                            "poses.pdbqt",
                            "docking.json",
                            "request.json",
                        )
                    ):
                        raise ValueError("Incomplete worker output")
                    if (part / "docking.json").exists():
                        data = json.loads((part / "docking.json").read_text())
                        if "pose_sdf" in data:
                            data["pose_sdf"] = str((cache / "best.sdf").resolve())
                            write_json(part / "docking.json", data)
                    else:
                        # A timeout or native worker failure still counts and stays a failure.
                        data = result
                        write_json(part / "docking.json", data)
                    write_json(
                        part / "receipt.json",
                        dict(
                            key=key,
                            assets=self.assets,
                            hashes={p.name: sha256(p) for p in part.iterdir() if p.is_file()},
                        ),
                    )
                    os.rename(part, cache)
            receipt = json.loads((cache / "receipt.json").read_text())
            files = {
                p.name: sha256(p)
                for p in cache.iterdir()
                if p.is_file() and p.name != "receipt.json"
            }
            if (
                receipt != dict(key=key, assets=self.assets, hashes=files)
                or json.loads((cache / "request.json").read_text()) != request
            ):
                raise ValueError("Saved docking request or results changed")
            shutil.copytree(cache, directory, ignore=shutil.ignore_patterns("receipt.json"))
            data = json.loads((directory / "docking.json").read_text())
            if "pose_sdf" in data:
                data["pose_sdf"] = str((directory / "best.sdf").resolve())
                write_json(directory / "docking.json", data)
            self.receipts.append(
                dict(
                    key=key,
                    cache_hit=reused,
                    request_sha256=sha256(directory / "request.json"),
                    result_sha256=sha256(directory / "docking.json"),
                    cache_sha256=sha256(cache / "receipt.json"),
                    candidate=directory.name,
                    stage=directory.parent.name,
                    status=data["status"],
                )
            )
            return data

    def verify(self, directory, log, smiles, task, seed):
        """Bind a copied result to the complete cached worker, including its exact task."""
        request = dict(smiles=smiles, seed=seed % 2147483646 + 1, task=task.model_dump(mode="json"))
        key = digest([self.assets, request])
        cache = self.root / key
        cached = json.loads((cache / "docking.json").read_text())
        if "pose_sdf" in cached:
            cached["pose_sdf"] = str((directory / "best.sdf").resolve())
        files = {
            p.name: sha256(p) for p in cache.iterdir() if p.is_file() and p.name != "receipt.json"
        }
        copied = {p.name: sha256(p) for p in directory.iterdir() if p.is_file()}
        if (
            json.loads((cache / "receipt.json").read_text())
            != dict(key=key, assets=self.assets, hashes=files)
            or json.loads((directory / "request.json").read_text()) != request
            or json.loads((directory / "docking.json").read_text()) != cached
            or copied != {**files, "docking.json": log["result_sha256"]}
            or log["key"] != key
            or log["stage"] != directory.parent.name
            or log["candidate"] != directory.name
            or log["status"] != cached["status"]
            or type(log["cache_hit"]) is not bool
            or log["request_sha256"] != copied["request.json"]
            or log["cache_sha256"] != sha256(cache / "receipt.json")
        ):
            raise ValueError("Worker does not match sealed cache, protocol or receipt")
        return cached
