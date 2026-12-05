"""Substitute the variant query into each frozen parent monomer A3M."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(manifest_path, parent_msas, destination):
    manifest = json.loads(manifest_path.read_text())
    if destination.exists():
        raise FileExistsError(destination)
    alignments = {}
    for name, parent in manifest["parents"].items():
        lines = (parent_msas / f"{name}.a3m").read_text().splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith(">"))
        if lines[header + 1] != parent["reference_sequence"]:
            raise ValueError(f"Parent A3M query mismatch for {name}")
        if not any(line.startswith(">") for line in lines[header + 2:]):
            raise ValueError(f"No homolog rows for {name}")
        if not lines[header + 2].startswith(">"):
            raise ValueError(f"Expected single-line ColabFold query for {name}")
        alignments[name] = (lines, header + 1)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "queries"
        out.mkdir()
        for key, endpoint in manifest["endpoints"].items():
            lines, query = alignments[endpoint["parent"]]
            variant_lines = lines.copy()
            variant_lines[query] = endpoint["sequence"]
            (out / f"{key}.a3m").write_text("\n".join(variant_lines) + "\n")
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("parent_msas", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.parent_msas, args.destination)
