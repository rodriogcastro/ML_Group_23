"""Time-based folds shared by the group (notebooks 02, 03 and 04).

Usage:
    from validation import TemporalFolds, load_dates
    dates = load_dates()                                   # purchase_date indexed by ID
    OUTER = TemporalFolds(dates, n_splits=5)               # assessment (nested CV, model comparison)
    INNER = TemporalFolds(dates, n_splits=3)               # hyperparameter search inside each outer fold

    cross_validate(pipe, X_train, y_train, cv=OUTER, ...)
    CachedSearchCV(..., cv=INNER)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

GAP_DAYS = 90          # the target looks 90 days ahead
FIRST_BLOCK = 0.5      # the first fold trains on at least 50% of the rows


def load_dates(path="../data/clean/X_train_clean.csv"):
    """purchase_date of the training rows (80%), indexed by ID, read from the clean data of Notebook 2."""
    dates = pd.read_csv(path, index_col=0, usecols=["ID", "purchase_date"]).squeeze("columns")
    return pd.to_datetime(dates)


class TemporalFolds(BaseCrossValidator):
    """Expanding time window, with a gap of GAP_DAYS days between training and validation.

    The folds are built from the dates of the rows received in X (looked up by
    index/ID), so the same object works on the whole training set (outer folds)
    and inside the training part of an outer fold (inner folds).
    """

    shuffle = False   # deterministic folds: the course CachedSearchCV can reuse its cache

    def __init__(self, dates, n_splits=5, gap_days=GAP_DAYS, first_block=FIRST_BLOCK):
        self.dates = dates
        self.n_splits = n_splits
        self.gap_days = gap_days
        self.first_block = first_block

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def _dates_of(self, X):
        """Dates of the rows of X: looked up by ID when X has an index. Some estimators
        (LogisticRegressionCV, RFECV) pass a numpy array to split(): then X must hold all
        the rows of `dates`, sorted by date, and the sorted dates are used by position."""
        if hasattr(X, "index"):
            return pd.to_datetime(self.dates.loc[X.index])
        if len(X) != len(self.dates):
            raise ValueError(f"X has no index and {len(X)} rows, but dates has {len(self.dates)}: "
                             "cannot match the rows to their dates")
        return pd.to_datetime(self.dates.sort_values())

    def split(self, X, y=None, groups=None):
        d = self._dates_of(X).to_numpy().astype("datetime64[ns]")
        cuts = np.quantile(d.astype("int64"), np.linspace(self.first_block, 1, self.n_splits + 1))
        cuts = cuts.astype("datetime64[ns]")
        gap = np.timedelta64(self.gap_days, "D")
        for start, end in zip(cuts[:-1], cuts[1:]):
            train_idx = np.where(d <= start - gap)[0]
            val_idx = np.where((d > start) & (d <= end))[0]
            yield train_idx, val_idx

    def describe(self, X):
        """Table with the dates and size of each fold (to show in the notebook)."""
        d = self._dates_of(X)
        rows = []
        for k, (tr, va) in enumerate(self.split(X), start=1):
            rows.append({"fold": k,
                         "train": f"{d.iloc[tr].min():%Y-%m-%d} → {d.iloc[tr].max():%Y-%m-%d}",
                         "train rows": len(tr),
                         "validation": f"{d.iloc[va].min():%Y-%m-%d} → {d.iloc[va].max():%Y-%m-%d}",
                         "validation rows": len(va),
                         "gap (days)": (d.iloc[va].min() - d.iloc[tr].max()).days})
        return pd.DataFrame(rows).set_index("fold")
