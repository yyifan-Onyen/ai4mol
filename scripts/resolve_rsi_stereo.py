"""Freeze all stereochemical variants of unresolved DOCKSTRING inputs, before evaluation."""

import argparse
from pathlib import Path

from ligand_opt.rsi_stereo import expanded
from ligand_opt.rsi_study import check_split
from ligand_opt.utils import sha256, write_json


def resolve(path, output):
    source = check_split(path)
    if "source_split" in source:
        raise ValueError("Already resolved")
    output.mkdir(parents=True, exist_ok=False)
    rows = expanded(source["entries"], output)
    manifest = dict(
        source,
        source_split=str(path),
        source_split_sha256=sha256(path),
        entries=rows,
        stereo="All stereoisomers at unspecified DOCKSTRING centres, sorted by canonical SMILES",
    )
    dest = output / "split.json"
    write_json(dest, manifest)
    check_split(dest)
    print(len(source["entries"]), "source tasks,", len(rows), "resolved tasks,", sha256(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    resolve(args.split.resolve(), args.output.resolve())
