"""Early stopping and local-write/read-only-existing frozen feature cache."""
import math
import sqlite3
import sys
import bootstrap
sys.path.insert(0, str(bootstrap.PROJECT / "Code"))
from scorer.cache import FeatureCache


class EarlyStopping:
    def __init__(self, patience, min_delta):
        if patience < 1 or min_delta < 0:
            raise ValueError("Invalid early stopping settings")
        self.patience, self.min_delta = patience, min_delta
        self.best, self.reference = float("inf"), float("inf")
        self.best_epoch, self.stale = None, 0

    def update(self, value, epoch):
        if not math.isfinite(value):
            raise ValueError("Nonfinite validation metric")
        save_best = value < self.best
        if save_best:
            self.best, self.best_epoch = value, epoch
        if value < self.reference - self.min_delta:
            self.reference, self.stale = value, 0
        else:
            self.stale += 1
        return save_best, self.stale >= self.patience


class _Row:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class _ReadThrough:
    def __init__(self, local, existing):
        self.local, self.existing = local, existing
        self.existing_hits = 0

    def execute(self, sql, parameters=()):
        if sql.startswith("SELECT ") and "FROM features WHERE key=?" in sql:
            row = self.local.execute(sql, parameters).fetchone()
            if row is None:
                row = self.existing.execute(sql, parameters).fetchone()
                self.existing_hits += int(row is not None)
            return _Row(row)
        return self.local.execute(sql, parameters)

    def commit(self):
        self.local.commit()

    def close(self):
        self.local.close()
        self.existing.close()


class ExperimentCache(FeatureCache):
    def __init__(self, root, existing_root, extractor, identity, feature_batch_size=8):
        super().__init__(root, extractor, identity, feature_batch_size=feature_batch_size)
        source = existing_root / self.path.parent.name / "features.sqlite"
        self.source = source if source.exists() else None
        if self.source:
            existing = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
            self.db = _ReadThrough(self.db, existing)
