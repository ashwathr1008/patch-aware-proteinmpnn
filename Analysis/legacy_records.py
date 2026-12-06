"""Locate published 10k run records after their move to Supplemental."""
from pathlib import Path


def legacy_record(root: Path, original: Path) -> Path:
    """Keep original paths in provenance records and support local reruns."""
    if original.is_file():
        return original
    relative = original.relative_to(root / "Results")
    return root / "Supplemental/historical_results/legacy_10k" / relative
