"""Frozen, protein-specific lookups. Only an explicit tool call returns a record."""

import json
from pathlib import Path

import gemmi

from . import bindingdb
from .memory_bank import fingerprint
from .target_references import REFERENCE_TOOLS, uniprot_record
from .utils import sha256

CATALOG = Path(__file__).with_name("pair_references.json")
LOOKUPS = {
    "read_uniprot_record": "Read the chosen human protein's UniProt function and feature annotations.",
    "read_pdb_entry": "Inspect a deposited PDB structure, its experimental context and chain coverage.",
    "read_alphafold_db": "Read an AlphaFold DB single-protein model summary and confidence, where available.",
    "read_string_partners": "Read STRING functional associations, which need not be direct binding.",
    bindingdb.TOOL: bindingdb.DESCRIPTION,
}


class ProteinSources:
    def __init__(self, data, info):
        self.data = data
        self.info = info
        self.catalog = json.loads(CATALOG.read_text())
        self.digest = sha256(CATALOG)
        self.binding_dir = data.parent / "bindingdb" / "prepared"
        self.binding_files = {}
        for spec in self.catalog.values():
            path = self.binding_dir / (spec["accession"] + ".json")
            if path.is_file():
                self.binding_files[path.name] = sha256(path)
        if self.binding_files:
            self.digest = fingerprint([self.digest, self.binding_files])

    def _bindingdb(self, spec, files):
        acc = spec["accession"]
        path = self.binding_dir / (acc + ".json")
        if path.name in self.binding_files:
            digest = self.binding_files[path.name]
            if sha256(path) != digest:
                raise ValueError("BindingDB snapshot changed during run")
            files.append(dict(file="bindingdb/prepared/" + path.name, sha256=digest, accession=acc))
            return bindingdb.unpack(json.loads(path.read_text()), acc)
        page = spec["bindingdb"]
        if page["accession"] != acc:
            raise ValueError("BindingDB reference mismatch")
        return bindingdb.summarize(
            acc,
            page["url"],
            page["scope"],
            page["records"],
            checked_on=page["checked_on"],
            additional_url=page.get("additional_url"),
        )

    def _read(self, name, accession):
        path = self.data / "raw" / name
        meta = self.data / "source" / "provenance.json"
        alt = self.data / "source" / (Path(name).stem.lower() + ".json")
        provenance = json.loads(meta.read_text())["files"].get(name) if meta.exists() else None
        if not provenance and alt.exists():
            provenance = json.loads(alt.read_text())
        digest = sha256(path)
        if provenance and digest != provenance["sha256"]:
            raise ValueError("Source checksum mismatch")
        return path, dict(file=name, sha256=digest, accession=accession)

    def lookup(self, tool, protein):
        spec = self.catalog[protein]
        acc = spec["accession"]
        source = REFERENCE_TOOLS[tool]
        result = dict(
            protein=protein,
            accession=acc,
            source=source,
            cached=True,
            catalog_sha256=self.digest,
            status="ok",
        )
        files = []

        def raw(name):
            path, item = self._read(name, acc)
            files.append(item)
            return path

        try:
            obj = json.loads(raw(acc + ".json").read_text())
            record = uniprot_record(lambda _: obj, acc)
            if (
                record["accession"] != acc
                or record["taxon_id"] != 9606
                or obj["genes"][0]["geneName"]["value"] != protein
            ):
                raise ValueError("Wrong target")
            if source == "uniprot":
                url = f"https://www.uniprot.org/uniprotkb/{acc}/entry"
                features = [
                    [
                        f["type"],
                        f.get("description", ""),
                        f["location"]["start"].get("value"),
                        f["location"]["end"].get("value"),
                    ]
                    for f in obj.get("features", [])
                    if f["type"]
                    in {
                        "Domain",
                        "Binding site",
                        "Zinc finger",
                        "Active site",
                        "DNA binding",
                        "Region",
                        "Motif",
                    }
                ]
                functions = [
                    t["value"]
                    for c in obj.get("comments", [])
                    if c["commentType"] == "FUNCTION"
                    for t in c.get("texts", [])
                ]
                data = dict(
                    entry=record["entry"],
                    organism=record["organism"],
                    length=len(record["sequence"]),
                    function=functions,
                    features=features,
                    version=obj.get("entryAudit", {}).get("entryVersion"),
                )
            elif source == "bindingdb":
                data = self._bindingdb(spec, files)
                url = data["url"]
            elif source == "pdb":
                code = spec["pdb"]
                url = f"https://www.rcsb.org/structure/{code}"
                ref = next(
                    r
                    for r in obj["uniProtKBCrossReferences"]
                    if r["database"] == "PDB" and r["id"] == code
                )
                props = {r["key"]: r["value"] for r in ref["properties"]}
                data = dict(entry_id=code, **props)
                if (self.data / "raw" / (code + ".cif")).exists():
                    block = gemmi.cif.read_file(str(raw(code + ".cif"))).sole_block()
                    if block.name.upper() != code:
                        raise ValueError("PDB identity mismatch")
                    data.update(title=gemmi.cif.as_string(block.find_value("_struct.title")))
                    if self.info.get("pocket") and code == self.info.get("template_pdb"):
                        data["reference_ligand_contacts"] = list(self.info["pocket"].values())
            elif source == "string":
                network = spec["string"]
                url = network["url"]
                sid = url.split("/")[-1]
                if sid not in record["string_ids"]:
                    raise ValueError("STRING cross-reference mismatch")
                data = dict(
                    query_string_id=sid,
                    partners=[dict(name=n, association_score=v) for n, v in network["partners"]],
                    source_type="Frozen network summary. Functional association is not direct binding.",
                )
            elif source == "alphafold_db":
                row = spec.get("alphafold_db")
                if row is None:
                    row = next(
                        r
                        for r in json.loads(raw("af.json").read_text())
                        if r["uniprotAccession"] == acc
                    )
                if row["uniprotAccession"] != acc:
                    raise ValueError("AlphaFold DB identity mismatch")
                url = row.get("url", f"https://alphafold.ebi.ac.uk/entry/{acc}")
                data = {
                    k: row[k]
                    for k in (
                        "entryId",
                        "globalMetricValue",
                        "latestVersion",
                        "modified",
                        "cifUrl",
                        "uniprotStart",
                        "uniprotEnd",
                        "fractionPlddtVeryLow",
                        "fractionPlddtVeryHigh",
                    )
                    if k in row
                }
                data["scope"] = (
                    "Monomer prediction. Confidence is not evidence of complex formation."
                )
            else:
                raise ValueError("Invalid database")
            return dict(**result, url=url, files=files, data=data)
        except (
            OSError,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            StopIteration,
            RuntimeError,
        ) as exc:
            result.update(status="unavailable", reason=type(exc).__name__, files=files)
            return result
