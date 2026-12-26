"""Build a self-contained interactive report from the current validated ensemble."""

from __future__ import annotations

import base64
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.spatial.distance import cdist

from .glue_geometry import heavy_map, pocket_transform, read_pose


def _illustrations(data, info, rows):
    base = Chem.MolFromSmiles(info["smiles"])
    rdDepictor.Compute2DCoords(base)
    base_ref = next(iter(Chem.SDMolSupplier(str(data / "prepared/lwk.sdf"))))
    ref = base_ref.GetConformer().GetPositions()
    ref_chain = gemmi.read_structure(str(data / "prepared/crbn.cif"))[0]["A"]

    def map2screen(atoms):
        return pocket_transform(atoms, ref_chain, info["pocket_indices"])

    def unit(x):
        return x / np.linalg.norm(x)

    def basis(path):
        mol, a, t, ok = read_pose(path, info, info["smiles"])
        target = map2screen(a)(
            [list(atom.pos) for atom, r in t if atom.name == "CA" and 326 <= r.seqid.num <= 331]
        ).mean(0)
        x = unit(ref[15:21].mean(0) - ref[:5].mean(0))
        z = unit(np.cross(x, target - ref.mean(0)))
        return np.column_stack([x, unit(np.cross(z, x)), z])

    def svg_for(smiles, site):
        m = Chem.MolFromSmiles(smiles)
        match, extras = heavy_map(base, m, site)
        rdDepictor.GenerateDepictionMatching2DStructure(m, base, atomMap=list(enumerate(match)))
        canvas = rdMolDraw2D.MolDraw2DSVG(445, 180)
        opts = canvas.drawOptions()
        opts.clearBackground = False
        opts.padding = 0.07
        opts.minFontSize = 10
        opts.maxFontSize = 19
        opts.bondLineWidth = 1.8
        highlights = {i: (0.99, 0.77, 0.42) for i in extras}
        if site:
            highlights[match[site - 1]] = (0.73, 0.88, 0.91)
        else:
            highlights = {i - 1: (0.74, 0.89, 0.93) for i in (9, 17, 18, 19, 24, 25)}
            for i in highlights:
                m.GetAtomWithIdx(i).SetProp("atomNote", str(i + 1))
        canvas.DrawMolecule(
            m, highlightAtoms=list(highlights), highlightAtomColors=highlights, highlightBonds=[]
        )
        canvas.FinishDrawing()
        data = canvas.GetDrawingText()
        return data[data.index("<svg") :]

    def structure(cif, smi, site, frame):
        mol, a, t, ok = read_pose(cif, info, smi)
        match, extra = heavy_map(base, mol, site)
        raw = mol.GetConformer().GetPositions()
        transform = map2screen(a)

        def project(x):
            return ((transform(x) - ref.mean(0)) @ frame).round(3).tolist()

        def backbone(atoms):
            traces = []
            prev = None
            chain = []
            for atom, r in atoms:
                if atom.name != "CA":
                    continue
                v = list(atom.pos)
                if prev is not None and (
                    r.seqid.num != prev + 1 or np.linalg.norm(np.array(v) - chain[-1]) > 4.6
                ):
                    if len(chain) >= 2:
                        traces.append(project(chain))
                    chain = []
                if min(np.linalg.norm(raw - np.array(v), axis=1)) < 10.5:
                    chain.append(v)
                    prev = r.seqid.num
                else:
                    if len(chain) >= 2:
                        traces.append(project(chain))
                    chain = []
                    prev = None
            if len(chain) >= 2:
                traces.append(project(chain))
            return traces

        dt = cdist(raw, np.asarray([list(a.pos) for a, _ in t]))
        valid = extra if extra else list(range(len(raw)))
        i, j = np.unravel_index(dt[valid].argmin(), dt[valid].shape)
        i = valid[i]
        atom, res = t[j]
        aa = [at for at, r in t if r.seqid.num == res.seqid.num]
        selected = next(n for n, at in enumerate(aa) if atom.name == at.name)
        yy = np.array([list(at.pos) for at in aa])
        adj = cdist(yy, yy)
        return dict(
            lig=project(raw),
            elements=[a.GetSymbol() for a in mol.GetAtoms()],
            bonds=[[e.GetBeginAtomIdx(), e.GetEndAtomIdx()] for e in mol.GetBonds()],
            extra=extra,
            chains=[backbone(a), backbone(t)],
            res=project(yy),
            res_bonds=np.argwhere(np.triu((adj > 0.8) & (adj <= 1.94), 1)).tolist(),
            li=int(i),
            ti=selected,
            label=f"{res.name.title()}{res.seqid.num} · {atom.name}",
            d=round(float(dt[i, j]), 6),
        )

    parent = rows[0]
    seed = next(iter(parent["samples"]))
    frame = basis(Path(parent["paths"][seed]) / parent["samples"][seed][0]["model"])
    for row in rows:
        smi, site = row["smiles"], row["site"]
        samples = []
        for seed, group in row["samples"].items():
            for j, pose in enumerate(group):
                view = structure(Path(row["paths"][seed]) / pose["model"], smi, site, frame)
                expected = pose["added_closest"]["distance_A"] if site else pose["nearest_YY1_A"]
                if abs(view["d"] - expected) > 0.001:
                    raise ValueError("Rendered contact differs from scored pose")
                samples.append(
                    dict(
                        seed=int(seed),
                        index=j + 1,
                        valid=pose["geometry_ok"],
                        problems=pose["failed_geometry_checks"],
                        overlap=pose["added_max_overlap_A"],
                        anchor=pose["anchor_rmsd_A"],
                        pocket=len(pose["pocket_retained"]),
                        added=pose["added_within_A"],
                        view=view,
                    )
                )
        mol = Chem.MolFromSmiles(smi)
        yield dict(
            svg=svg_for(smi, site),
            samples=samples,
            formula=rdMolDescriptors.CalcMolFormula(mol),
            key=Chem.MolToInchiKey(mol),
            mw=round(Descriptors.MolWt(mol), 2),
        )


def _embed(file):
    return base64.b64encode(gzip.compress(file.read_bytes(), mtime=0)).decode()


def render_html(root, info, rows, result, output):
    current = {c["candidate_id"]: c for c in result["candidates"]}
    menu = {
        r["smiles"]: r for r in json.loads((output / "prescreen.json").read_text()) if r["allowed"]
    }
    table = []
    files = ["comparison.csv", "candidates.sdf", "review.json"]
    if result["passed"]:
        files.append("shortlist.sdf")
    for row, images in zip(
        rows, _illustrations(root / "datasets/crbn_yy1", info, rows), strict=True
    ):
        cid = row["candidate_id"]
        c = current[cid]
        if c["valid_poses"]:
            files.extend([cid + ".sdf", cid + ".cif"])
        table.append(
            dict(
                **images,
                id=cid,
                name=c["name"],
                site=c["site"],
                ccd=c["parent_ccd_atom"],
                hits=menu.get(c["smiles"], {}).get("hits"),
                smi=c["smiles"],
                source=c["panel"],
                pass4=c["passed"],
                rank=c["rank"],
                raw=c["raw_4A"],
                counts=row["contacts"],
                med=c["median_added_A"],
                hold=c["holdout"],
                other=c["openfold3"],
                other_valid=c["openfold3_valid"],
                local=c["local"],
                vina=c["binary_vina"],
            )
        )
    table.sort(key=lambda r: (r["rank"] or 99, r["source"] == "parent", r["name"]))
    report = dict(
        rows=table,
        calls=result["tool_calls_by_name"],
        review=result["review"],
        primary=result["ternary_selected"],
        binary=result["binary_submitted"],
        origin=result["execution"],
        date=json.loads((output / "protocol.json").read_text())["started"][:10],
        structures=result["structures"],
        files={name: _embed(output / name) for name in files},
    )
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("glue_report.html").read_text()
    page = template.replace("/*DATA*/", payload.replace("<", r"\u003c"))
    (output / "report.html").write_text(page)


def render_pdf(root, output):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY"}
    }
    # Also support the standalone Playwright installation on the shared workstation.
    review = root / "tools/glue-review"
    if (review / "playwright").is_dir():
        env["PYTHONPATH"] = str(review) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("glue_print.py")), str(output)],
        env=env,
        timeout=120,
        check=True,
    )
