"""Verify the exact files added by Kirti's five new commits; no model execution."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify(source=HERE / "sources"):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        path = (source / row["path"]).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError("Source path escapes snapshot")
        raw = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if (len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]
                or blob != row["git_blob_sha1"]):
            raise ValueError("Snapshot mismatch: " + row["path"])
    return {"verified": True, "source_commit": manifest["source_commit"],
            "files": len(manifest["files"]), "bytes": sum(x["bytes"] for x in manifest["files"])}


if __name__ == "__main__":
    print(json.dumps(verify()))
