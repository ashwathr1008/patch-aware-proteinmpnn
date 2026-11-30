"""Export exact, pinned repository evidence; performs no training or inference."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "93da2aa8f61e6e13d365896d643e68295024d356"
FILES = {
    "endpoints.json": "Analysis/three_heads_rerun/endpoints.json",
    "train_three_heads.py": "Code/scorer/train_three_heads.py",
    "train_patch_head.py": "Code/scorer/train_patch_head.py",
    "three_heads.py": "Code/scorer/three_heads.py",
    "extract_patch_features.py": "Code/scorer/extract_patch_features.py",
    "extract_fullchain_features.py": "Code/scorer/extract_fullchain_features.py",
    "extract_swap_contrasts.py": "Analysis/extract_swap_contrasts.py",
    "publish.py": "Analysis/three_heads_rerun/publish.py",
    "subgroup_endpoints.py": "Code/scorer/subgroup_endpoints.py",
    "design.md": "Planning/Three_Heads_Clean_Rerun_Design.md",
    "plan.md": "Planning/Three_Heads_Clean_Rerun_Plan.md",
    "swap_contrasts_summary.json": "Analysis/stability_swaps/swap_contrasts_summary.json",
}


def main():
    target = HERE / "sources/kirti"
    target.mkdir(parents=True, exist_ok=True)
    records = []
    for name, source in FILES.items():
        data = subprocess.check_output(["git", "show", f"{COMMIT}:{source}"], cwd=ROOT)
        blob = subprocess.check_output(["git", "rev-parse", f"{COMMIT}:{source}"], cwd=ROOT).decode().strip()
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != blob:
            raise ValueError("Git object mismatch: " + source)
        output = target / name
        if output.exists() and output.read_bytes() != data:
            raise ValueError("Refusing to overwrite changed evidence: " + name)
        output.write_bytes(data)
        records.append(dict(path=output.relative_to(ROOT).as_posix(), source_path=source,
            source_commit=COMMIT, git_blob_sha1=blob, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
            url=f"https://github.com/ashwathr1008/patch-aware-proteinmpnn/blob/{COMMIT}/{source}"))
    manifest = dict(audit_date="2026-11-30", scope="Exact source and aggregate artifacts; not reconstructed run outputs",
                    files=records)
    (target / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    print(json.dumps(dict(exported=len(records), bytes=sum(x["bytes"] for x in records))))


if __name__ == "__main__":
    main()
