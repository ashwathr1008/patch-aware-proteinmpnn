"""Make a finished campaign citable without re-running it.

`train_three_heads.py` already writes `summary["config"] = vars(args)` and
`summary["runs"] = records`, so every flag and per-fit record of the two 25 November
campaigns survives. What it does not write is the digest of each input, the commit of
the driver, or which families landed in which fold. All three are recoverable: the
inputs are still on disk, the driver is at a known commit, and the fold assignment is
a deterministic function of `fold_seed` that can be checked against the folds visible
in the saved predictions.

`compare_configs` is the other half. The 149-channel and 173-channel campaigns are
only a clean ablation if they differ in nothing but their inputs; this reports whether
that holds instead of asserting it.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from train_patch_head import partition  # noqa: F401  (re-exported for tests)

CHUNK = 1 << 20
INPUT_KEYS = ("states", "lengths", "contrasts", "frozen")
# Flags that name where data came from or went, rather than what was computed.
PATH_KEYS = frozenset(INPUT_KEYS) | {"output"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fold_assignment(rows, folds, seed):
    """Which families each fold held out, reconstructed from the fold seed.

    Reuses `partition` rather than reimplementing the bucketing, so this cannot drift
    from what the driver actually did.
    """
    assignment = {}
    for index in range(folds):
        _, val_rows, test_rows = partition(rows, folds, index, seed)
        assignment[index] = {
            "test": sorted({row["family"] for row in test_rows}),
            "validation": sorted({row["family"] for row in val_rows}),
        }
    return assignment


def read_cohort_families(path, frozen_path=None, resolved_only=True):
    """The rows the driver actually fitted, not every row in the file.

    `train_three_heads.load_cohort` drops rows three ways before `partition` sees
    them: unresolved rows, zero-effect rows, and rows absent from the frozen
    reference. Reading the file unfiltered gets both halves of the record wrong. It
    overstates `cohort_contrasts` -- 98,505 instead of the 68,273 that were fitted --
    and, worse, `partition` shuffles the *family list*, so dropping even one family
    repermutes every fold. These filters must mirror `load_cohort` exactly.
    """
    keep_ids = None
    if frozen_path is not None:
        with Path(frozen_path).open(newline="", encoding="utf-8-sig") as handle:
            keep_ids = {row["contrast_id"] for row in csv.DictReader(handle)}
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if resolved_only and row.get("resolved") != "True":
                continue
            if "d" in row and float(row["d"]) == 0.0:
                continue
            if keep_ids is not None and row["contrast_id"] not in keep_ids:
                continue
            rows.append({"family": row["family"], "domain": row["domain"],
                         "contrast_id": row["contrast_id"]})
    if not rows:
        raise ValueError("No eligible contrasts in %s after the driver's filters" % path)
    return rows


def observed_test_families(path):
    """Fold -> families, as recorded in a campaign's own predictions."""
    observed = defaultdict(set)
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            observed[int(row["fold"])].add(row["family"])
    return {index: sorted(families) for index, families in observed.items()}


def compare_configs(a, b):
    """Whether two campaigns differ only in where their data came from."""
    differing = sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key))
    substantive = [key for key in differing if key not in PATH_KEYS]
    return {"comparable": not substantive, "differing": differing,
            "substantive_differences": substantive}


def recover(run_dir, driver_commit, decoding_orders=1):
    """Write `run_record.json` beside an existing campaign's summary."""
    run_dir = Path(run_dir)
    record_path = run_dir / "run_record.json"
    if record_path.exists():
        raise FileExistsError("Refusing to overwrite %s" % record_path)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = summary.get("config")
    if not config:
        raise ValueError("%s has no config block; nothing to recover" % run_dir)

    digests = {}
    for key in INPUT_KEYS:
        path = config.get(key)
        if not path:
            raise ValueError("config is missing the %r input path" % key)
        digests[key] = sha256(path)

    folds = int(config["folds"])
    if folds <= 1:
        raise ValueError(
            "%s used the committed split (folds=%s), which has no fold assignment to "
            "recover; only k-fold campaigns are supported" % (run_dir, config["folds"]))

    rows = read_cohort_families(config["contrasts"], config.get("frozen"))
    derived = fold_assignment(rows, folds, int(config["fold_seed"]))
    observed = observed_test_families(run_dir / "predictions.csv")
    # Every fold must be present and agree. Checking only the folds that happen to
    # appear would stamp a resumed or truncated campaign as verified while half its
    # assignment went unchecked -- and the validation lists are inferred from the
    # shuffle, so they are only trustworthy once every test bucket has matched.
    verified = (set(observed) == set(range(folds))
                and all(derived[index]["test"] == families
                        for index, families in observed.items()))

    record = {
        "run_dir": str(run_dir),
        "driver_commit": driver_commit,
        "decoding_orders": decoding_orders,
        "config": config,
        "input_sha256": digests,
        "cohort_contrasts": len(rows),
        "folds_observed": sorted(observed),
        # Keys are strings so that a consumer reading the JSON back indexes the same
        # way this code wrote it; json.dumps would stringify them regardless.
        "fold_assignment": {str(k): v for k, v in derived.items()},
        "fold_assignment_verified": verified,
        "runs": summary.get("runs", []),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--driver-commit", required=True)
    parser.add_argument("--decoding-orders", type=int, default=1)
    parser.add_argument("--compare", action="store_true",
                        help="also report whether the campaigns are a clean ablation")
    args = parser.parse_args()

    records = [recover(d, args.driver_commit, args.decoding_orders) for d in args.run_dirs]
    for record in records:
        print(json.dumps({"run_dir": record["run_dir"],
                          "fold_assignment_verified": record["fold_assignment_verified"],
                          "input_sha256": record["input_sha256"]}, indent=2), flush=True)
    if args.compare:
        if len(records) != 2:
            raise SystemExit("--compare needs exactly two run directories")
        verdict = compare_configs(records[0]["config"], records[1]["config"])
        shared = {key: records[0]["input_sha256"][key] == records[1]["input_sha256"][key]
                  for key in INPUT_KEYS}
        verdict["identical_inputs"] = shared
        print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
