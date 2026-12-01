"""Publish completed swap173 fits on the dedicated branch, with a durable retry log.

The explicit allowlist includes the small best and resumable head checkpoints,
not the pretrained backbone or feature cache. Git commits are local first; a
network failure leaves the commit ready for the next retry. Never force-push.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "Results/swap173-20261201"
BRANCH = "ashwath/swap173-20261201"
FIT_FILES = ("head.pt", "last.pt", "complete.json", "config.json", "signature.json",
             "history.json", "validation_metrics.json")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args, check=True):
    result = subprocess.run(["git", "-c", "safe.directory=" + str(ROOT), "-C", str(ROOT), *args], capture_output=True,
                            text=True, timeout=180)
    if check and result.returncode:
        raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result


def record(event):
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "publication_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **event)) + "\n")


def publish(paths, message):
    if git("branch", "--show-current").stdout.strip() != BRANCH:
        raise ValueError("Refusing to publish from another branch")
    # Unrelated staged work must never be swept into an unattended commit.
    staged = git("diff", "--cached", "--name-only").stdout.splitlines()
    relative = [p.resolve().relative_to(ROOT).as_posix() for p in paths]
    if set(staged) - set(relative):
        raise ValueError("Unexpected staged files; preserving them without committing")
    if paths:
        git("add", "-f", "--", *relative)
        changed = git("diff", "--cached", "--quiet", check=False)
        if changed.returncode == 1:
            git("commit", "-m", message)
        elif changed.returncode:
            raise RuntimeError("Cannot inspect staged changes")
    commit = git("rev-parse", "HEAD").stdout.strip()
    for attempt in range(3):
        result = git("push", "--porcelain", "origin", f"HEAD:refs/heads/{BRANCH}", check=False)
        if result.returncode == 0:
            remote = git("ls-remote", "--heads", "origin", BRANCH).stdout.split()
            if not remote or remote[0] != commit:
                raise RuntimeError("Push returned success but remote head differs")
            record(dict(status="pushed", commit=commit, files=relative))
            print(json.dumps(dict(publication="pushed", commit=commit, files=len(relative))), flush=True)
            return True
        record(dict(status="push_retry", commit=commit, attempt=attempt + 1,
                    error=result.stderr.strip()[-2000:]))
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    record(dict(status="pending_push", commit=commit, files=relative))
    print(json.dumps(dict(publication="pending_push", commit=commit)), flush=True)
    return False


def fit_paths(directory):
    directory = directory.resolve()
    rel = directory.relative_to(RUN.resolve()).parts
    if len(rel) != 4 or rel[0] != "swap" or rel[1] not in ("ranking", "regression") or \
            rel[2] not in ("whole_chain_mean", "local_mean") or rel[3] not in ("seed-137", "seed-271", "seed-409"):
        raise ValueError("Not one of the 12 prespecified fit paths")
    paths = [directory / name for name in FIT_FILES]
    if any(not p.is_file() or p.stat().st_size > 40 * 1024 * 1024 for p in paths):
        raise ValueError("Missing or unexpectedly large fit artifact")
    complete = json.loads((directory / "complete.json").read_text())
    if complete["head_sha256"] != digest(directory / "head.pt") or \
            complete["validation_sha256"] != digest(directory / "validation_metrics.json"):
        raise ValueError("Checkpoint or validation checksum differs from completion record")
    manifest = directory / "publication.json"
    manifest.write_text(json.dumps({"fit": "/".join(rel), "files": {
        p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in paths}}, indent=2) + "\n")
    return paths + [manifest]


def final_paths():
    if not (RUN / "test_results.json").exists():
        raise ValueError("Test evaluation is not complete")
    paths = []
    # Catch up any fit whose earlier upload failed, including both checkpoints.
    for objective in ("regression", "ranking"):
        for head in ("whole_chain_mean", "local_mean"):
            for seed in (137, 271, 409):
                paths.extend(fit_paths(RUN / "swap" / objective / head / f"seed-{seed}"))
    for pattern in ("swap/*/*/seed-*/test_metrics.json", "frozen/*.json"):
        paths.extend(RUN.glob(pattern))
    for name in ("selection.json", "test_results.json", "feature_parity.json", "precache_record.json",
                 "status.json", "runtime.json", "publication_events.jsonl"):
        p = RUN / name
        if p.is_file():
            paths.append(p)
    # Explicit artifact extensions; no transient files or pretrained weights.
    paths.extend(p for p in (ROOT / "Analysis/swap173").iterdir()
                 if p.is_file() and p.suffix in (".json", ".csv", ".md", ".py", ".png", ".pdf"))
    return sorted(set(paths))


def progress_paths():
    fits = []
    for path in sorted(RUN.glob("swap/*/*/seed-*/complete.json")):
        value = json.loads(path.read_text())
        fits.append(dict(run_id=path.parent.relative_to(RUN).as_posix(),
                         best_epoch=value["best_epoch"], epochs_run=value["epochs_run"],
                         validation_mae=value["validation"].get("mae"),
                         validation_accuracy=value["validation"]["family_macro_accuracy"],
                         head_sha256=value["head_sha256"]))
    state = json.loads((RUN / "status.json").read_text()) if (RUN / "status.json").exists() else {}
    path = RUN / "progress.json"
    path.write_text(json.dumps(dict(updated_utc=datetime.now(timezone.utc).isoformat(),
        phase=state.get("phase"), completed_fits=len(fits), expected_fits=12,
        completed_regression=sum("/regression/" in f["run_id"] for f in fits),
        completed_ranking=sum("/ranking/" in f["run_id"] for f in fits),
        test_results_available=(RUN / "test_results.json").exists(), fits=fits), indent=2) + "\n")
    return [path] + [RUN / name for name in ("runtime.json", "status.json") if (RUN / name).exists()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", nargs="?", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if sum((args.fit is not None, args.final, args.retry)) != 1:
        parser.error("Choose a fit path, --final or --retry")
    try:
        paths = fit_paths(args.fit) if args.fit else final_paths() if args.final else []
        if not args.retry:
            paths = sorted(set(paths + progress_paths()))
        label = args.fit.relative_to(RUN).as_posix() if args.fit and args.fit.is_absolute() else str(args.fit)
        ok = publish(paths, "Publish swap173 analysis and held-out results" if args.final else
                     f"Publish completed swap173 fit {label}" if args.fit else "Retry swap173 publication")
        if args.final and not ok:
            raise SystemExit(2)
    except Exception as exc:
        record(dict(status="publication_failed", error=str(exc)))
        print(json.dumps(dict(publication="failed", error=str(exc))), flush=True)
        # Preserve training progress if network publication fails. Final phase
        # returns failure so the supervisor never claims successful delivery.
        if args.final or args.retry:
            raise


if __name__ == "__main__":
    main()
