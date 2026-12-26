from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Pocket(Record):
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    @field_validator("size")
    @classmethod
    def check_size(cls, value):
        if any(not 0 < x <= 50 for x in value) or math.prod(value) > 64000:
            raise ValueError("Docking box edges must be in (0,50] Å and volume <= 64000 Å³")
        return value


class Target(Record):
    name: str = Field(min_length=1)
    receptor_pdbqt: Path
    pocket: Pocket
    uniprot_id: str | None = None
    pdb_id: str | None = None
    assay_target_id: str | None = None
    references: Path | None = None
    assays: Path | None = None


class Ligand(Record):
    smiles: str = Field(min_length=1)
    reference_sdf: Path | None = None


class Constraints(Record):
    scaffold_smiles: str | None = Field(default=None, min_length=1)
    scaffold_smarts: str | None = Field(default=None, min_length=1)
    min_similarity: float = Field(default=0.4, ge=0, le=1)
    max_mw: float = Field(default=650, gt=0)
    min_qed: float = Field(default=0.1, ge=0, le=1)
    min_logp: float = -2
    max_logp: float = 7
    max_rotatable_bonds: int = Field(default=15, ge=0)

    @model_validator(mode="after")
    def check_range(self):
        if (self.scaffold_smiles is None) == (self.scaffold_smarts is None):
            raise ValueError("Specify exactly one of scaffold_smiles and scaffold_smarts")
        if self.min_logp > self.max_logp:
            raise ValueError("min_logp must be <= max_logp")
        return self


class Budget(Record):
    max_steps: int = Field(default=5, ge=1, le=100)
    max_docking_evaluations: int = Field(default=12, ge=1, le=1000)
    candidates_per_step: int = Field(default=3, ge=1, le=16)
    max_proposals: int = Field(default=100, ge=1, le=10000)


class DockingConfig(Record):
    scoring_function: Literal["vina", "vinardo"] = "vina"
    exhaustiveness: int = Field(default=4, ge=1, le=128)
    n_poses: int = Field(default=3, ge=1, le=20)
    cpu: int = Field(default=2, ge=1, le=32)
    timeout_seconds: int = Field(default=180, ge=1, le=3600)
    conformer_fallback: Literal["heavy_first"] | None = None

    @model_serializer(mode="wrap")
    def _wire(self, handler):
        """Keep old, explicitly hydrogenated protocols byte-compatible on re-read."""
        data = handler(self)
        if self.conformer_fallback is None:
            data.pop("conformer_fallback", None)
        return data


class CodexSettings(Record):
    max_tool_calls: int = Field(default=64, ge=4, le=10000)
    timeout_seconds: int = Field(default=600, ge=10, le=7200)
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    failure_credit: bool = True
    failure_memory: Path | None = None
    evidence_mode: Literal["optional", "required", "off"] = "optional"


class Task(Record):
    schema_version: Literal[1] = 1
    task_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    target: Target
    initial_ligand: Ligand
    constraints: Constraints
    budget: Budget = Field(default_factory=Budget)
    docking: DockingConfig = Field(default_factory=DockingConfig)
    codex: CodexSettings = Field(default_factory=CodexSettings)
    min_improvement: float = Field(default=0.5, ge=0)
    provenance: str = "user-supplied"


class Edit(Record):
    operation: Literal["attach", "replace_atom", "remove_terminal"] = Field(
        description="attach adds a fragment; replace_atom changes one element; remove_terminal deletes an end atom"
    )
    atom_index: int = Field(ge=0, description="Atom index in the inspected parent canonical SMILES")
    fragment_smiles: str = Field(description=(
        "For attach, use exactly an attachment_examples fragment such as [*]F. "
        "For replace_atom, use a single element C, N, O, F, Cl, Br or S WITHOUT [*]. "
        "For remove_terminal, use an empty string."
    ))
    rationale: str = Field(pattern=r"\S", description="Short explanation of this local edit")


class EditBatch(Record):
    proposals: list[Edit] = Field(max_length=16)
    stop: bool


def load_task(path: Path) -> Task:
    path = path.resolve()
    task = Task.model_validate(yaml.safe_load(path.read_text()))
    if task.target.references is not None:
        task.target.references = (path.parent / task.target.references).resolve()
    if task.target.assays is not None:
        task.target.assays = (path.parent / task.target.assays).resolve()
    if task.codex.failure_memory is not None:
        task.codex.failure_memory = (path.parent / task.codex.failure_memory).resolve()
    task.target.receptor_pdbqt = (path.parent / task.target.receptor_pdbqt).resolve()
    if task.initial_ligand.reference_sdf is not None:
        task.initial_ligand.reference_sdf = (
            path.parent / task.initial_ligand.reference_sdf
        ).resolve()
    if not task.target.receptor_pdbqt.is_file():
        raise ValueError(f"Prepared receptor not found: {task.target.receptor_pdbqt}")
    reference = task.initial_ligand.reference_sdf
    if reference is not None and not reference.is_file():
        raise ValueError(f"Reference ligand not found: {reference}")
    from .chemistry import molecule, scaffold_query

    initial = molecule(task.initial_ligand.smiles)
    scaffold = scaffold_query(task.constraints)
    if not initial.HasSubstructMatch(scaffold, useChirality=True):
        raise ValueError("Initial ligand does not contain the required scaffold")
    if reference is not None:
        from rdkit import Chem

        ref = next(iter(Chem.SDMolSupplier(str(reference), removeHs=True)), None)
        if ref is None or Chem.MolToSmiles(ref) != Chem.MolToSmiles(initial):
            raise ValueError(
                "Reference SDF must describe the same molecule as initial_ligand.smiles"
            )
    return task
