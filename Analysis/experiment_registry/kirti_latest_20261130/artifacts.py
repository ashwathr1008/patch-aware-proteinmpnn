"""Verify pinned Git sources and materialize only this audit's cached LFS inputs.

No network access or scientific execution. First fetch the documented LFS paths,
then use --materialize to copy verified payloads into an ignored audit directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_sources():
    manifest = json.loads((HERE / "sources/manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        path = (ROOT / row["snapshot_path"]).resolve()
        if not path.is_relative_to(HERE.resolve()):
            raise ValueError("Snapshot path escapes audit")
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if len(data) != row["bytes"] or sha(data) != row["sha256"] or blob != row["git_blob_sha1"]:
            raise ValueError("Source identity differs: " + row["source_path"])
        if "lfs_oid" in row:
            expected = f"version https://git-lfs.github.com/spec/v1\noid sha256:{row['lfs_oid']}\nsize {row['lfs_size']}\n".encode()
            if data != expected:
                raise ValueError("LFS pointer metadata differs")
    return manifest


def materialize(manifest, output, media):
    output = output.resolve()
    for row in manifest["files"]:
        # Keep archived .gitattributes inert even if output is later inspected with Git.
        name = "gitattributes.snapshot.txt" if row["source_path"] == ".gitattributes" else row["source_path"]
        target = (output / name).resolve()
        if not target.is_relative_to(output):
            raise ValueError("Artifact path escapes output")
        if "lfs_oid" in row:
            oid = row["lfs_oid"]
            source = media / oid[:2] / oid[2:4] / oid
            data = source.read_bytes()
            if len(data) != row["lfs_size"] or sha(data) != oid:
                raise ValueError("Cached LFS object differs: " + row["source_path"])
        else:
            data = (ROOT / row["snapshot_path"]).read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("Refusing to overwrite different bytes: " + name)
        else:
            target.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "Runs/kirti-latest-artifacts")
    parser.add_argument("--media-dir", type=Path)
    args = parser.parse_args()
    manifest = verify_sources()
    if args.materialize:
        media = args.media_dir
        if media is None:
            env = subprocess.check_output(["git", "lfs", "env"], cwd=ROOT, text=True)
            media = Path(next(line.split("=", 1)[1] for line in env.splitlines() if line.startswith("LocalMediaDir=")))
        materialize(manifest, args.output, media)
    print(json.dumps({"source_commit": manifest["source_commit"], "verified_source_files": len(manifest["files"]),
                      "lfs_objects": sum("lfs_oid" in row for row in manifest["files"]), "materialized": args.materialize}))


if __name__ == "__main__":
    main()
