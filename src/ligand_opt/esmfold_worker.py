"""Local ESMFold2 inference in the predictor's own Python environment."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def predict(input_path, out):
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    job = json.loads(input_path.read_text())
    model = EsmFold2Model.from_pretrained(job["model"], device="cuda").eval()
    chains = [ProteinInput(id=c, sequence=s) for c, s in job["proteins"].items()]
    chains.append(LigandInput(id=job["ligand_id"], smiles=job["smiles"]))
    result = ESMFold2InputBuilder().fold(
        model, StructurePredictionInput(sequences=chains), num_loops=3,
        num_sampling_steps=50, num_diffusion_samples=1, seed=job["seed"],
    )
    out.mkdir()
    (out / "model.cif").write_text(result.complex.to_mmcif())
    (out / "confidence.json").write_text(json.dumps({
        "mean_plddt": float(result.plddt.mean()), "ptm": float(result.ptm),
        "iptm": float(result.iptm),
    }, allow_nan=False))


if __name__ == "__main__":
    predict(Path(sys.argv[1]), Path(sys.argv[2]))
