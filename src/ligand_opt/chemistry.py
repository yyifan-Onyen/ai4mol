from __future__ import annotations

import random

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import QED, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from .models import Constraints, Edit

FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)
FRAGMENTS = ("[*]F", "[*]Cl", "[*]C", "[*]O", "[*]C#N", "[*]OC", "[*]C(=O)N")


def molecule(smiles: str) -> Chem.Mol:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        raise ValueError("Invalid or empty SMILES")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Supply a single ligand component; handle salts explicitly")
    if any(a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError("Dummy atoms and radicals are not supported as ligands")
    return mol


def canonical(smiles: str) -> str:
    return Chem.MolToSmiles(molecule(smiles), isomericSmiles=True)


def properties(mol: Chem.Mol) -> dict:
    return {
        "mw": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "qed": QED.qed(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "formal_charge": Chem.GetFormalCharge(mol),
    }


def scaffold_query(constraints: Constraints) -> Chem.Mol:
    if constraints.scaffold_smarts is not None:
        query = Chem.MolFromSmarts(constraints.scaffold_smarts)
        if query is None or query.GetNumAtoms() == 0:
            raise ValueError("Invalid or empty scaffold SMARTS")
        return query
    return molecule(constraints.scaffold_smiles)


def assess(smiles: str, initial: str, constraints: Constraints) -> dict:
    mol = molecule(smiles)
    initial_mol = molecule(initial)
    scaffold = scaffold_query(constraints)
    props = properties(mol)
    similarity = DataStructs.TanimotoSimilarity(
        FINGERPRINT.GetFingerprint(mol), FINGERPRINT.GetFingerprint(initial_mol)
    )
    violations = []
    if not mol.HasSubstructMatch(scaffold, useChirality=True):
        violations.append("scaffold_missing")
    checks = (
        (similarity >= constraints.min_similarity, "similarity_below_minimum"),
        (props["mw"] <= constraints.max_mw, "molecular_weight_above_maximum"),
        (props["qed"] >= constraints.min_qed, "qed_below_minimum"),
        (constraints.min_logp <= props["logp"] <= constraints.max_logp, "logp_outside_range"),
        (props["rotatable_bonds"] <= constraints.max_rotatable_bonds, "too_many_rotatable_bonds"),
    )
    violations.extend(reason for passed, reason in checks if not passed)
    return {
        "properties": props,
        "similarity": similarity,
        "feasible": not violations,
        "violations": violations,
    }


def atom_table(smiles: str) -> list[dict]:
    return [
        {
            "index": a.GetIdx(),
            "element": a.GetSymbol(),
            "aromatic": a.GetIsAromatic(),
            "hydrogens": a.GetTotalNumHs(),
            "degree": a.GetDegree(),
        }
        for a in molecule(smiles).GetAtoms()
    ]


def apply_edit(smiles: str, edit: Edit) -> str:
    mol = molecule(smiles)
    if edit.atom_index >= mol.GetNumAtoms():
        raise ValueError("Atom index is outside the parent molecule")
    index = edit.atom_index
    atom = mol.GetAtomWithIdx(index)
    rw = Chem.RWMol(mol)
    if edit.operation == "attach":
        if atom.GetTotalNumHs() < 1:
            raise ValueError("Attachment requires an atom with a replaceable hydrogen")
        fragment = Chem.MolFromSmiles(edit.fragment_smiles)
        if fragment is None or len(Chem.GetMolFrags(fragment)) != 1:
            raise ValueError("Invalid attachment fragment")
        for item in fragment.GetAtoms():
            item.SetAtomMapNum(0)
        allowed = {Chem.MolToSmiles(Chem.MolFromSmiles(value)) for value in FRAGMENTS}
        if Chem.MolToSmiles(fragment) not in allowed:
            raise ValueError("Attachment fragment is outside the shared benchmark vocabulary")
        dummies = [a for a in fragment.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1 or dummies[0].GetDegree() != 1:
            raise ValueError("Attachment fragment must have one terminal [*] anchor")
        if fragment.GetNumHeavyAtoms() > 6:
            raise ValueError("Attachment fragment exceeds the six-heavy-atom limit")
        dummy = dummies[0]
        neighbor = dummy.GetNeighbors()[0].GetIdx()
        if (
            fragment.GetBondBetweenAtoms(dummy.GetIdx(), neighbor).GetBondType()
            != Chem.BondType.SINGLE
        ):
            raise ValueError("Attachment anchor must have a single bond")
        offset = mol.GetNumAtoms()
        rw = Chem.RWMol(Chem.CombineMols(mol, fragment))
        if atom.GetNumExplicitHs():
            rw.GetAtomWithIdx(index).SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
        rw.AddBond(index, offset + neighbor, Chem.BondType.SINGLE)
        rw.RemoveAtom(offset + dummy.GetIdx())
    elif edit.operation == "remove_terminal":
        if atom.GetDegree() != 1 or atom.IsInRing():
            raise ValueError("Only a terminal atom can be removed")
        rw.RemoveAtom(index)
    else:
        replacement = Chem.MolFromSmiles(edit.fragment_smiles)
        if replacement is None or replacement.GetNumAtoms() != 1:
            raise ValueError("Atom replacement requires one element, e.g. N, F, or Cl")
        new_atom = replacement.GetAtomWithIdx(0)
        if new_atom.GetAtomicNum() not in {6, 7, 8, 9, 16, 17, 35}:
            raise ValueError("Unsupported replacement element")
        target = rw.GetAtomWithIdx(index)
        if atom.GetIsAromatic() and new_atom.GetAtomicNum() not in {6, 7}:
            raise ValueError("Aromatic replacements are limited to C and N")
        target.SetAtomicNum(new_atom.GetAtomicNum())
        target.SetFormalCharge(new_atom.GetFormalCharge())
        target.SetNumExplicitHs(0)
        target.SetNoImplicit(False)
    edited = rw.GetMol()
    with rdBase.BlockLogs():
        Chem.SanitizeMol(edited)
    Chem.AssignStereochemistry(edited, cleanIt=True, force=True)
    old_unspecified = sum(
        tag == "?" for _, tag in Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    )
    new_unspecified = sum(
        tag == "?" for _, tag in Chem.FindMolChiralCenters(edited, includeUnassigned=True)
    )
    if new_unspecified > old_unspecified:
        raise ValueError(
            "Edit introduces unspecified stereochemistry; explicit stereoisomer design is required"
        )
    return canonical(Chem.MolToSmiles(edited, isomericSmiles=True))


def enumerate_edits(smiles: str, seed: int) -> list[Edit]:
    choices = []
    for atom in molecule(smiles).GetAtoms():
        index = atom.GetIdx()
        if atom.GetTotalNumHs() > 0:
            for fragment in FRAGMENTS:
                choices.append(
                    Edit(
                        operation="attach",
                        atom_index=index,
                        fragment_smiles=fragment,
                        rationale="Rule-based local attachment",
                    )
                )
        if atom.GetDegree() == 1 and not atom.IsInRing():
            choices.append(
                Edit(
                    operation="remove_terminal",
                    atom_index=index,
                    fragment_smiles="",
                    rationale="Remove a terminal atom",
                )
            )
        elements = ("C", "N") if atom.GetIsAromatic() else ("C", "N", "O", "F", "Cl", "Br", "S")
        for element in elements:
            if element != atom.GetSymbol():
                choices.append(
                    Edit(
                        operation="replace_atom",
                        atom_index=index,
                        fragment_smiles=element,
                        rationale="Single-atom substitution",
                    )
                )
    random.Random(seed).shuffle(choices)
    return choices
