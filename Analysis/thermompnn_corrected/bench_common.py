"""Small standard-library helpers shared by corrected benchmark tools."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "local_heads"))
from local_metrics import (TIE_TOLERANCE, aggregate_seed_metrics, correctness, finite,
                           paired_bootstrap, preference, require_close, score,
                           validate_predictions, validate_truth)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def relative(path):
    return os.path.relpath(Path(path).resolve(), ROOT).replace("\\", "/")


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def save_checked(path, content):
    path = Path(path)
    if path.exists() and path.read_bytes() != content:
        raise ValueError("Refusing to replace different frozen artifact: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)


def mutations(parent, sequence):
    if not parent or len(parent) != len(sequence) or set(parent + sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Incomplete/noncanonical/unaligned endpoint")
    return [f"{a}{i+1}{b}" for i, (a, b) in enumerate(zip(parent, sequence)) if a != b]


def input_state():
    record = read_json(HERE / "inputs/manifest.json")
    if digest(HERE / "protocol.json") != record["protocol_sha256"]:
        raise ValueError("Protocol changed after input freezing")
    for name, value in record["exports"].items():
        if digest(HERE / name) != value:
            raise ValueError("Frozen input changed: " + name)
    return record, read_csv(HERE / "inputs/common_test_pairs.csv"), read_json(HERE / "inputs/parents.json")
