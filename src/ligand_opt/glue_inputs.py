"""Validated inputs for CRBN–LWK–YY1. All atom IDs are relative to the fixed parent."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import gemmi
import requests
import yaml
from rdkit import Chem
from rdkit.Chem import rdFreeSASA
from scipy.spatial.distance import cdist

from .benchmark_data import prepare_receptor
from .chemistry import canonical, molecule
from .models import Task
from .utils import sha256, utc_now, write_json

SOURCES = {
    "7U8F.cif": "https://files.rcsb.org/download/7U8F.cif",
    "LWK.cif": "https://files.rcsb.org/ligands/download/LWK.cif",
    "P25490.json": "https://rest.uniprot.org/uniprotkb/P25490.json",
    "Q96SW2.json": "https://rest.uniprot.org/uniprotkb/Q96SW2.json",
    "af.json": "https://alphafold.ebi.ac.uk/api/prediction/P25490",
    "AF-P25490-F1-model_v6.cif": "https://alphafold.ebi.ac.uk/files/AF-P25490-F1-model_v6.cif",
}
LWK_KEY = "OMISHRJQMYQPMG-QFIPXVFZSA-N"


def fetch(raw: Path):
    raw.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for name, url in SOURCES.items():
        path = raw / name
        temp = raw / (name + ".part")
        if not path.exists():
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            temp.write_bytes(response.content)
        source = path if path.exists() else temp
        if name.endswith(".cif"):
            block = gemmi.cif.read_file(str(source)).sole_block()
            if block.name != name.split(".")[0].split("-model")[0]:
                raise ValueError(f"Incorrect source identity in {name}")
            version = (
                block.find_value("_chem_comp.pdbx_modified_date")
                if name == "LWK.cif"
                else list(block.find_values("_pdbx_audit_revision_history.revision_date"))[-1]
            )
        else:
            obj = json.loads(source.read_text())
            if name == "af.json":
                if obj[0]["uniprotAccession"] != "P25490":
                    raise ValueError("Wrong AlphaFold DB entry")
                version = obj[0]["latestVersion"]
            else:
                if obj["primaryAccession"] != path.stem or obj["organism"]["taxonId"] != 9606:
                    raise ValueError(f"Wrong human UniProt record for {name}")
                version = obj["entryAudit"]["entryVersion"]
        if source == temp:
            temp.replace(path)
        provenance[name] = dict(
            url=url, version=version, sha256=sha256(path), bytes=path.stat().st_size
        )
    write_json(raw.parent / "source/provenance.json", {"checked": utc_now(), "files": provenance})


def sequence(chain):
    return gemmi.one_letter_code([r.name for r in chain])


def parent_ligand(block, residue):
    """Rebuild bonds by CCD name, check the 3D stereoisomer, then map to canonical order."""
    orders = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE}
    ligand = Chem.RWMol()
    indices = {}
    for a in residue:
        if a.element.is_hydrogen:
            continue
        indices[a.name] = ligand.AddAtom(Chem.Atom(a.element.atomic_number))
    if len(indices) != 31 or ligand.GetNumAtoms() != 31:
        raise ValueError("Expected a single intact LWK conformer")
    for a, b, kind in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"]):
        if a in indices and b in indices:
            ligand.AddBond(indices[a], indices[b], orders[kind])
    pose = Chem.Conformer(len(indices))
    for name, i in indices.items():
        pose.SetAtomPosition(i, list(residue[name][0].pos))
    ligand.AddConformer(pose)
    Chem.SanitizeMol(ligand)
    Chem.AssignStereochemistryFrom3D(ligand)
    smiles = canonical(Chem.MolToSmiles(ligand))
    ccd = {
        canonical(r.str(1))
        for r in block.find("_pdbx_chem_comp_descriptor.", ["type", "descriptor"])
        if r.str(0) == "SMILES_CANONICAL"
    }
    if ccd != {smiles} or Chem.MolToInchiKey(ligand) != LWK_KEY:
        raise ValueError("7U8F ligand, stereochemistry and CCD do not agree")
    mol = molecule(smiles)
    match = ligand.GetSubstructMatch(mol, useChirality=True)
    if len(match) != 31:
        raise ValueError("Incomplete canonical LWK atom map")
    mapped_pose = Chem.Conformer(len(match))
    for i, idx in enumerate(match):
        mapped_pose.SetAtomPosition(i, pose.GetAtomPosition(idx))
    mol.AddConformer(mapped_pose)
    mol.SetProp("_Name", "7U8F A:502 LWK")
    return mol, [list(indices)[idx] for idx in match]


def profile_yy1(raw, expected):
    chain = gemmi.read_structure(str(raw / "AF-P25490-F1-model_v6.cif"))[0]["A"]
    if sequence(chain) != expected or [r.seqid.num for r in chain] != list(range(1, 415)):
        raise ValueError("YY1 sequence/coordinate mismatch")
    atoms = [atom for r in chain for atom in r if not atom.element.is_hydrogen]
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atoms))
    table = Chem.GetPeriodicTable()
    for atom in atoms:
        idx = mol.AddAtom(Chem.Atom(atom.element.atomic_number))
        conf.SetAtomPosition(idx, list(atom.pos))
    mol.AddConformer(conf)
    rdFreeSASA.CalcSASA(mol, [table.GetRvdw(a.element.atomic_number) for a in atoms])
    features = json.loads((raw / "P25490.json").read_text())["features"]
    fingers = [
        (f["location"]["start"]["value"], f["location"]["end"]["value"], f["description"])
        for f in features
        if f["type"] == "Zinc finger"
    ]
    rows = []
    idx = 0
    for r in chain:
        end = idx + sum(not a.element.is_hydrogen for a in r)
        sasa = sum(mol.GetAtomWithIdx(i).GetDoubleProp("SASA") for i in range(idx, end))
        idx = end
        rows.append(
            dict(
                residue=r.name,
                index=r.seqid.num,
                plddt=round(r["CA"][0].b_iso, 2),
                sasa_A2=round(sasa, 3),
                zinc_finger=next(
                    (n for start, stop, n in fingers if start <= r.seqid.num <= stop), None
                ),
            )
        )
    return rows


def template(structure, prepared):
    s = structure.clone()
    s.remove_ligands_and_waters()
    s.remove_empty_chains()
    while len(s[0]) > 1:
        del s[0][-1]
    for items in (s.entities, s.connections, s.assemblies, s.helices, s.sheets):
        items.clear()
    s.setup_entities()
    a = s[0][0]
    if a.name != "A" or [r.seqid.num for r in a] != list(range(69, 443)):
        raise ValueError("Unexpected CRBN coordinates")
    s.entities[0].full_sequence = [r.name for r in a]
    for i, r in enumerate(a, 1):
        r.label_seq = i
    s.name = "crbn"
    s.make_mmcif_document().write_file(str(prepared / "crbn.cif"))
    s.write_minimal_pdb(str(prepared / "crbn.pdb"))
    return a


def receptor(prepared, chain):
    completed = prepared / "completed.pdb"
    if not completed.exists():
        from openmm import Platform
        from openmm.app import PDBFile
        from pdbfixer import PDBFixer

        fix = PDBFixer(
            filename=str(prepared / "crbn.pdb"), platform=Platform.getPlatformByName("Reference")
        )
        fix.findMissingResidues()
        if fix.missingResidues:
            raise ValueError("CRBN chain has unresolved residues")
        fix.findMissingAtoms()
        fix.addMissingAtoms(seed=17)
        with completed.open("w") as stream:
            PDBFile.writeFile(fix.topology, fix.positions, stream, keepIds=True)
    fixed = gemmi.read_structure(str(completed))[0]["A"]
    added = {}
    for r, other in zip(chain, fixed, strict=True):
        if (
            r.seqid != other.seqid
            or r.name != other.name
            or any(a.pos.dist(other[a.name][0].pos) > 0.001 for a in r)
        ):
            raise ValueError("Side chain completion changed deposited coordinates")
        extra = sorted({a.name for a in other} - {a.name for a in r})
        if extra:
            added[str(r.seqid)] = extra
    return prepare_receptor(completed, prepared / "prepared_A"), added


def alignments(raw, seqs, boltz_python):
    msa = raw / "msa"
    stage = raw / "msa.part"
    if not msa.exists():
        stage.mkdir(exist_ok=True)
        command = (
            "from boltz.main import compute_msa; from pathlib import Path; "
            "import json,sys; compute_msa(json.loads(sys.argv[1]), 'crbn_yy1', "
            "Path(sys.argv[2]), 'https://api.colabfold.com', 'greedy')"
        )
        with (raw.parent / "source/msa.log").open("a") as log:
            subprocess.run(
                [str(boltz_python), "-c", command, json.dumps(seqs), str(stage)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1800,
            )
    records = {}
    for k, seq in seqs.items():
        path = (msa if msa.exists() else stage) / f"{k}.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if (
            not rows
            or rows[0]["sequence"] != seq
            or any(sum(not c.islower() for c in r["sequence"]) != len(seq) for r in rows)
        ):
            raise ValueError(f"Invalid MSA for {k}")
        records[k] = dict(
            rows=len(rows),
            paired=sum(r["key"] != "-1" for r in rows),
            bytes=path.stat().st_size,
            sha256=sha256(path),
        )
    if not msa.exists():
        stage.rename(msa)
    return records


def prepare(root: Path):
    data = root / "datasets/crbn_yy1"
    raw, out = data / "raw", data / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    fetch(raw)
    structure = gemmi.read_structure(str(raw / "7U8F.cif"))
    chain = template(structure, out)
    seqs = {
        "A": sequence(chain),
        "T": json.loads((raw / "P25490.json").read_text())["sequence"]["value"],
    }
    if seqs["A"] != json.loads((raw / "Q96SW2.json").read_text())["sequence"]["value"][68:]:
        raise ValueError("CRBN sequence differs from Q96SW2 residues 69–442")
    write_json(out / "yy1_profile.json", profile_yy1(raw, seqs["T"]))
    ref = next(r for r in structure[0]["A"] if r.name == "LWK" and r.seqid.num == 502)
    mol, names = parent_ligand(gemmi.cif.read_file(str(raw / "LWK.cif")).sole_block(), ref)
    with Chem.SDWriter(str(out / "lwk.sdf")) as writer:
        writer.write(mol)
    coords = mol.GetConformer().GetPositions()
    pocket = {}
    for i, r in enumerate(chain, 1):
        distance = cdist(coords, [list(a.pos) for a in r]).min()
        if distance <= 4:
            pocket[i] = dict(residue=r.name, auth_id=r.seqid.num, distance=round(distance, 4))
    pdbqt, added = receptor(out, chain)
    smiles = Chem.MolToSmiles(mol)
    task = Task.model_validate(
        dict(
            task_id="crbn_7u8f_lwk",
            target=dict(
                name="CRBN A:69-442 from 7U8F (binary docking only)",
                pdb_id="7U8F",
                uniprot_id="Q96SW2",
                receptor_pdbqt=pdbqt,
                pocket=dict(center=coords.mean(axis=0).tolist(), size=[23, 23, 23]),
            ),
            initial_ligand=dict(smiles=smiles, reference_sdf=out / "lwk.sdf"),
            constraints=dict(scaffold_smiles=smiles, min_similarity=0.55),
            budget=dict(
                max_steps=5, candidates_per_step=2, max_docking_evaluations=11, max_proposals=10
            ),
            docking=dict(cpu=2, exhaustiveness=8, n_poses=5),
            codex=dict(timeout_seconds=1800, max_tool_calls=64),
            provenance="7U8F A:502, neutral S-LWK from CCD. Ternary screening is separate.",
        )
    )
    (out / "task.yaml").write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
    msa = alignments(raw, seqs, root / "tools/boltz2/bin/python")
    info = dict(
        sequences=seqs,
        pocket_indices=list(pocket),
        pocket=pocket,
        msa=msa,
        smiles=smiles,
        atom_names=names,
        completed_side_chains=added,
        atom_numbering="1-based canonical RDKit LWK order, edit_ligand index = map - 1",
        sha256={
            name: sha256(out / name)
            for name in ["task.yaml", "crbn.cif", "lwk.sdf", "yy1_profile.json", pdbqt.name]
        },
    )
    write_json(out / "inputs.json", info)
    return info
