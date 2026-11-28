"""Local runtime paths; never write bytecode into the upstream checkout."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def configure():
    local = HERE / ".deps"
    existing = PROJECT / "Data/cache/scorer_test_packages"
    # Reuse installed inference libraries, then fill missing small dependencies locally.
    if existing.is_dir():
        sys.path.append(str(existing))
    if local.is_dir():
        sys.path.insert(0, str(local))


configure()
