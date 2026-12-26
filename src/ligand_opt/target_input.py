"""Resolve a single protein input into a prepared receptor and a proposed search site."""

from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

from .benchmark_data import prepare_receptor
from .docking import receptor_atoms
from .models import Pocket, Task, load_task
from .utils import sha256, utc_now, write_json

DEMO = Path(__file__).resolve().parents[2] / "data/demo"
PDB = re.compile(r"[0-9][A-Z0-9]{3}")
UNIPROT = re.compile(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})")
MAX_BYTES = 10_000_000


class TargetError(ValueError):
    """Give Studio a translatable reason without sending raw file paths to the browser."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def catalog(root: Path) -> dict:
    """Only index the project's pinned development manifests, never past evaluation runs."""
    entries = {}
    for name, profile in (
        ("molgenbench", "full_release_parallel_smoke"),
        ("dockstring", "full_release_smoke"),
    ):
        path = root / "datasets" / name / "prepared" / profile / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if manifest["benchmark"] != name:
            raise ValueError("Mismatched target library")
        for entry in manifest["tasks"]:
            if entry["evaluation_role"] != "development_only":
                continue
            if name == "dockstring" and entry.get("source_split") != "train":
                continue
            key = entry["target"]
            if key in entries:
                raise ValueError(f"Ambiguous library target {key}")
            entries[key] = (name, entry)
    return entries


def prepared(identifier: str, root: Path) -> tuple[Task, dict] | None:
    if identifier in {"1IEP", "P00520"} and (DEMO / "task.yaml").is_file():
        hashes = {
            row["file"]: row["sha256"]
            for row in json.loads((DEMO / "provenance.json").read_text())["sources"]
        }
        task = load_task(DEMO / "task.yaml")
        if (
            task.target.pdb_id != "1IEP"
            or sha256(task.target.receptor_pdbqt) != hashes["1iep_receptor.pdbqt"]
            or sha256(task.initial_ligand.reference_sdf) != hashes["1iep_ligand.sdf"]
        ):
            raise ValueError("Invalid 1IEP reference files")
        task.target.uniprot_id = "P00520"
        return task, dict(
            source="Vina tutorial",
            site="reference",
            chain="A",
            name="ABL1 · 1IEP · P00520",
            seed_source="reference",
        )
    match = catalog(root).get(identifier)
    if not match:
        return None
    name, entry = match
    path = Path(entry["path"])
    if sha256(path) != entry["task_sha256"]:
        raise ValueError("Library task checksum mismatch")
    task = load_task(path)
    if (
        task.target.name != identifier
        or task.task_id != entry["task_id"]
        or sha256(task.target.receptor_pdbqt) != entry["receptor_sha256"]
    ):
        raise ValueError("Library identity or receptor mismatch")
    if name == "molgenbench":
        if (
            task.target.uniprot_id != identifier
            or sha256(task.initial_ligand.reference_sdf) != entry["source_reference_sha256"]
        ):
            raise ValueError("Invalid library reference pose")
        return task, dict(
            source="MolGenBench",
            site="reference",
            name=identifier,
            seed_source="reference",
            chain=None,
        )
    return task, dict(
        source="DOCKSTRING", site="library", name=identifier, seed_source="train", chain=None
    )


def validate_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9]{2,10}", value.strip()):
        raise ValueError("Expected one PDB ID, UniProt accession or library target")
    return value.strip().upper()


def _fetch(root: Path, kind: str, filename: str, url: str) -> Path:
    folder = root / "datasets" / kind / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    meta = path.with_suffix(".source.json")
    if path.is_file() and meta.is_file():
        record = json.loads(meta.read_text())
        if (
            record["source"] != url
            or path.stat().st_size > MAX_BYTES
            or sha256(path) != record["sha256"]
        ):
            raise ValueError("Cached target file failed verification")
        return path
    with requests.get(url, timeout=(5, 20), stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise TargetError("lookup", f"{kind} lookup failed (HTTP {response.status_code})")
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
            part = Path(tmp.name)
            try:
                for chunk in response.iter_content(65536):
                    if tmp.tell() + len(chunk) > MAX_BYTES:
                        raise ValueError("Structure or record exceeds 10 MB")
                    tmp.write(chunk)
                tmp.close()
                if kind == "rcsb":
                    header = part.read_bytes().split(b"\n", 1)[0]
                    if (
                        not header.startswith(b"HEADER")
                        or header[62:66].decode() != path.stem.upper()
                    ):
                        raise ValueError("PDB identity mismatch")
                elif json.loads(part.read_bytes()).get("primaryAccession") != path.stem:
                    raise ValueError("UniProt identity mismatch")
                record = dict(
                    source=url,
                    size=part.stat().st_size,
                    sha256=sha256(part),
                    version=response.headers.get("Last-Modified"),
                    retrieved_at=utc_now(),
                )
                part.replace(path)
                write_json(meta, record)
            finally:
                part.unlink(missing_ok=True)
    return path


def _structures(record: dict) -> list[str]:
    ranked = []
    for entry in record.get("uniProtKBCrossReferences", []):
        if entry.get("database") != "PDB" or not PDB.fullmatch(entry["id"]):
            continue
        fields = {p["key"]: p["value"] for p in entry.get("properties", [])}
        if fields.get("Method") != "X-ray":
            continue
        resolution = re.match(r"[0-9]+(?:\.[0-9]+)?", fields.get("Resolution", ""))
        ranked.append((float(resolution[0]) if resolution else 99, entry["id"]))
    return [code for _, code in sorted(ranked)[:4]]


def _protein(data: bytes, accession: str | None = None):
    """Use one complete chain. Refuse to silently pick between different proteins."""
    if not 0 < len(data) <= MAX_BYTES or b"\0" in data:
        raise ValueError("Expected a PDB file up to 10 MB")
    chains, mapping, groups = defaultdict(list), defaultdict(set), defaultdict(list)
    for line in data.decode("ascii", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("DBREF ") and line[26:32].strip() == "UNP":
            mapping[line[12]].add(line[33:41].strip())
        if not line.startswith(("ATOM  ", "HETATM")) or line[16:17] not in {" ", "A", "1"}:
            continue
        if len(line) < 54:
            raise ValueError("Truncated atom record")
        element = line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]
        if element in {"H", "D"}:
            continue
        xyz = tuple(float(line[i : i + 8]) for i in (30, 38, 46))
        if not np.isfinite(xyz).all() or max(map(abs, xyz)) > 10000:
            raise ValueError("Invalid atom coordinates")
        if line.startswith("ATOM  "):
            chains[line[21]].append(line[:16] + " " + line[17:80])
        elif line[17:20].strip() not in {"HOH", "DOD"}:
            groups[(line[21], line[17:20].strip(), line[22:27].strip())].append((element, xyz))
    sequences = {
        k: tuple(r[17:20] for r in rows if r[12:16].strip() == "CA") for k, rows in chains.items()
    }
    eligible = [
        k
        for k, seq in sequences.items()
        if len(seq) >= 20 and (not accession or mapping[k] == {accession})
    ]
    if not eligible:
        raise TargetError("chain", "No matching protein chain with at least 20 residues")
    if not accession and len(eligible) > 1:
        ids = {tuple(sorted(mapping[k])) for k in eligible}
        if len(ids) != 1 or (ids == {()} and len({sequences[k] for k in eligible}) != 1):
            raise TargetError(
                "ambiguous", "Multiple proteins found. Supply a UniProt ID or a single chain PDB"
            )
    key = max(eligible, key=lambda k: len(sequences[k]))
    if len(mapping[key]) > 1 or len(chains[key]) > 30000 or len(sequences[key]) > 3500:
        raise ValueError("Chimeric or oversized chain requires manual preparation")
    if len(chains[key]) < 4 * len(sequences[key]):
        raise TargetError(
            "backbone", "Full atomic coordinates required. A backbone trace is insufficient"
        )
    return key, chains[key], groups, next(iter(mapping[key]), None)


def _cavity_samples(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank clusters of empty, surrounded grid points. A geometric hypothesis only."""
    axes = [np.arange(a, b, 1.5) for a, b in zip(coords.min(0), coords.max(0), strict=True)]
    if np.prod([len(axis) for axis in axes]) > 1_500_000:
        raise ValueError("Structure too large for local site search")
    tree = cKDTree(coords)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    clearance = tree.query(grid)[0]
    points = grid[(clearance >= 3.4) & (clearance <= 5.5)]
    # Reject exposed surfaces by checking for opposing walls along 13 axes.
    if len(points) == 0:
        raise ValueError("No accessible pocket found")
    directions = np.indices((3, 3, 3)).reshape(3, -1).T[:13] - 1
    enclosure = np.zeros(len(points), dtype=int)
    for d in directions / np.linalg.norm(directions, axis=1)[:, None]:

        def hit(sign):
            return (tree.query(points + sign * d * 5, distance_upper_bound=2.8)[0] < 2.8) | (
                tree.query(points + sign * d * 8, distance_upper_bound=2.8)[0] < 2.8
            )

        enclosure += hit(1) & hit(-1)
    buried = points[enclosure >= 6]
    if len(buried) < 10:
        raise ValueError("No sufficiently enclosed site found")
    volume = cKDTree(buried).query_ball_point(buried, 6, return_length=True)
    if volume.max() < 10:
        raise ValueError("No sufficiently large site found")
    return buried, volume, enclosure[enclosure >= 6]


def cavity_candidates(coords: np.ndarray, method: str) -> list[np.ndarray]:
    """Rank separated sites using only the receptor, without any pose or pocket labels."""
    points, volume, depth = _cavity_samples(coords)
    if method == "peak6":
        centers, scores = points, volume * depth
    elif method == "density9":
        tree = cKDTree(points)
        scores = np.empty(len(points))
        centers = np.empty_like(points)
        for start in range(0, len(points), 512):
            neighborhoods = tree.query_ball_point(
                points[start : start + 512], 9, return_sorted=True
            )
            for i, rows in enumerate(neighborhoods, start):
                scores[i] = depth[rows].sum()
                centers[i] = points[rows].mean(0)
    else:
        raise ValueError("Unknown pocket estimator")
    ranked = []
    for idx in np.argsort(-scores, kind="stable"):
        if scores[idx] <= 0:
            break
        point = centers[idx]
        if all(np.linalg.norm(point - other) >= 10 for other in ranked):
            ranked.append(point)
            if len(ranked) == 3:
                break
    return ranked


def cavity(coords: np.ndarray) -> np.ndarray:
    return cavity_candidates(coords, "peak6")[0]


def site(receptor: Path, chain: str, groups: dict) -> tuple[Pocket, dict]:
    coords, _ = receptor_atoms(receptor)
    tree = cKDTree(coords)
    candidates = []
    for (key, name, number), atoms in groups.items():
        if key != chain or not 8 <= len(atoms) <= 60 or sum(x == "C" for x, _ in atoms) < 5:
            continue
        xyz = np.array([a[1] for a in atoms])
        distances = tree.query(xyz)[0]
        contacts = int(np.sum(distances <= 4.5))
        if contacts >= 5 and distances.min() >= 1.8:
            candidates.append((contacts, name + number, xyz))
    if candidates:
        _, label, xyz = max(candidates, key=lambda x: x[0])
        center = (xyz.max(0) + xyz.min(0)) / 2
        size = np.maximum(20, np.ptp(xyz, axis=0) + 12)
        return Pocket(center=tuple(center), size=tuple(size)), dict(site="bound", marker=label)
    default = cavity_candidates(coords, "peak6")
    alternate = cavity_candidates(coords, "density9")[0]
    return Pocket(center=tuple(default[0]), size=(20, 20, 20)), dict(
        site="estimated",
        localization=dict(
            method="peak6",
            alternative="density9",
            centers=[v.tolist() for v in default],
            alternative_center=alternate.tolist(),
            separation=float(np.linalg.norm(default[0] - alternate)),
        ),
    )


def structure(identifier: str | None, data: bytes | None, root: Path, output: Path, progress):
    accession = None
    if data is not None:
        choices = [None]
    elif PDB.fullmatch(identifier):
        choices = [identifier]
    elif UNIPROT.fullmatch(identifier):
        accession = identifier
        path = _fetch(
            root,
            "uniprot",
            f"{identifier}.json",
            f"https://rest.uniprot.org/uniprotkb/{identifier}.json",
        )
        record = json.loads(path.read_text())
        if record.get("primaryAccession") != identifier:
            raise ValueError("UniProt identity mismatch")
        choices = _structures(record)
        if not choices:
            raise TargetError(
                "unlinked", "No linked X-ray structure. Supply a full atomic PDB file"
            )
    else:
        raise ValueError("Unknown library name. Use a PDB ID or a primary UniProt accession")
    failed = []
    for code in choices:
        progress("structure")
        folder = output / (code or "input")
        folder.mkdir()
        try:
            if code:
                path = _fetch(
                    root,
                    "rcsb",
                    f"{code.lower()}.pdb",
                    f"https://files.rcsb.org/download/{code}.pdb",
                )
            else:
                path = folder / "input.pdb"
                path.write_bytes(data)
            chain, rows, groups, mapped = _protein(path.read_bytes(), accession)
            pdb = folder / "chain.pdb"
            pdb.write_text("\n".join(rows) + "\n")
            try:
                receptor = prepare_receptor(pdb, folder / "receptor")
            except ValueError as exc:
                raise TargetError("preparation", str(exc)) from exc
            progress("site")
            try:
                pocket, info = site(receptor, chain, groups)
            except ValueError as exc:
                raise TargetError("pocket", str(exc)) from exc
            return (
                receptor,
                pocket,
                dict(
                    **info,
                    source="RCSB" if code else "PDB",
                    name=code or "PDB",
                    pdb=code,
                    uniprot=accession or (mapped if mapped and UNIPROT.fullmatch(mapped) else None),
                    chain=chain.strip() or "–",
                    seed_source="screen",
                    input_sha256=sha256(path),
                    excluded_groups=len(groups),
                    skipped=failed,
                ),
            )
        except (ValueError, requests.RequestException) as exc:
            failed.append({"pdb": code, "reason": str(exc)})
            write_json(output / "skipped.json", failed)
            if len(choices) == 1:
                raise
    raise TargetError(
        "unusable", "No usable linked structure. See skipped.json or supply a single chain PDB"
    )
