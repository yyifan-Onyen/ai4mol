from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def redact(value: str) -> str:
    for name in ("AZURE_OPENAI_API_KEY","OPENAI_API_KEY","CODEX_API_KEY"):
        secret=os.environ.get(name)
        if secret:
            value=value.replace(secret,"[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    path.write_text(redact(text) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_sha256(folder: Path | None = None) -> str:
    digest = hashlib.sha256()
    source = folder if folder is not None else Path(__file__).parent
    for path in sorted(source.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def versions() -> dict[str, str]:
    result = {}
    for name in (
        "ligand-optimization", "rdkit", "vina", "meeko", "openai", "pydantic",
        "openai-codex", "openai-codex-cli-bin", "mcp",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
