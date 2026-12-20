"""Feature selection steps of Notebook 3, shared by Notebook 4.

Copied unchanged from Notebook 3 (Section 1.1 and Section 6); if Notebook 3 changes its choice,
update CHOSEN_SELECTION here.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from notebooks.functions.recipe import build_preprocessor
from notebooks.functions.validation import TemporalFolds, load_dates

RANDOM_STATE = 42
SCORING = "roc_auc"   # used by make_selector (RFECV, forward selection), as in Notebook 3


# ==== Notebook 3, Section 1.1 ======================================================================

from scipy.stats import chi2_contingency, pointbiserialr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFECV, SelectFromModel, SequentialFeatureSelector

# no information by construction (project brief): a reference in Notebook 3, removed from the final pipeline
NOISE_COLS = ("random_noise",)


# -- scores -----------------------------------------------------------------------------------------

def typed_scores(matrix, outcome):
    """Relevance of each column to the 0/1 target, in [0, 1], as in the Week 4 practical:
    Cramer's V for 0/1 columns and |point-biserial r| for the other columns.
    A constant column scores 0."""
    matrix = np.asarray(matrix, dtype=float)
    target = np.asarray(outcome, dtype=int)
    scores = []
    for j in range(matrix.shape[1]):
        values = matrix[:, j]
        if np.isin(values, [0.0, 1.0]).all():
            table = pd.crosstab(pd.Series(values), pd.Series(target))
            if min(table.shape) < 2:
                scores.append(0.0)
                continue
            statistic = chi2_contingency(table, correction=False)[0]
            scores.append(np.sqrt(statistic / (table.to_numpy().sum() * (min(table.shape) - 1))))
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                scores.append(abs(pointbiserialr(target, values).statistic))
    return np.nan_to_num(np.asarray(scores, dtype=float))


# -- selectors with fit(frame, y) + get_support() (Week 4 practical) ---------------------------------

class CorrelationFilter:
    """Keeps up to `k` columns by relevance, skipping any column whose |Pearson r| with a column
    already kept is above `redundancy`; None removes either limit."""

    def __init__(self, k=None, redundancy=None, scores=typed_scores):
        self.k = k
        self.redundancy = redundancy
        self.scores = scores

    def fit(self, frame, outcome):
        matrix = pd.DataFrame(frame).to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            relevance = self.scores(matrix, outcome)
            between = np.nan_to_num(np.abs(np.corrcoef(matrix, rowvar=False)))
        keep = []
        for candidate in np.argsort(relevance)[::-1]:     # most relevant first
            if len(keep) == self.k:
                break
            if self.redundancy is not None and any(between[candidate, c] > self.redundancy for c in keep):
                continue
            keep.append(int(candidate))
        self.support_ = np.zeros(matrix.shape[1], dtype=bool)
        self.support_[keep] = True
        return self

    def get_support(self):
        return self.support_


class Vote:
    """Keeps the columns that at least `minimum` of the named selectors keep."""

    def __init__(self, members, minimum):
        self.members = members
        self.minimum = minimum

    def fit(self, frame, outcome):
        votes = sum(np.asarray(member.fit(frame, outcome).get_support(), dtype=int)
                    for member in self.members.values())
        self.support_ = votes >= self.minimum
        return self

    def get_support(self):
        return self.support_


# -- transformers -----------------------------------------------------------------------------------

class RareDummyFilter(TransformerMixin, BaseEstimator):
    """Drops 0/1 columns that are 1 (or 0) in fewer than `min_freq` of the training rows of the fold,
    constant columns, and the columns named in `drop`.

    min_freq=0 keeps every column except constant ones.
    """

    def __init__(self, min_freq=0.0, drop=()):
        self.min_freq = min_freq
        self.drop = drop

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        binary = X.isin([0, 1]).all()
        share = X.mean()
        rare = binary & ((share < self.min_freq) | (share > 1 - self.min_freq))
        constant = X.nunique() <= 1
        named = X.columns.isin(list(self.drop))
        self.support_ = ~(rare | constant).to_numpy() & ~named
        return self

    def get_support(self):
        return self.support_

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]


class FoldSelector(TransformerMixin, BaseEstimator):
    """Pipeline step around a selector with fit(frame, y) + get_support() (the two classes above,
    or any scikit-learn selector).

    Selectors with their own internal cross-validation (RFECV, SequentialFeatureSelector) receive
    the time-based folds of the rows they are fitted on: `inner_cv` (a TemporalFolds) is split on
    the training rows of the current fold, by date, and the list of splits is passed as `cv`.
    No StratifiedKFold and no shuffling ever happen inside the selection.
    """

    def __init__(self, selector=None, inner_cv=None):
        self.selector = selector
        self.inner_cv = inner_cv

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if self.selector is None:                      # "no selector": keep everything
            self.support_ = np.ones(X.shape[1], dtype=bool)
            return self
        selector = clone(self.selector, safe=False)
        if self.inner_cv is not None:
            splits = list(self.inner_cv.split(X))      # dates looked up by ID (X keeps the index)
            _set_inner_cv(selector, splits)
        y = pd.Series(np.asarray(y), index=X.index)
        self.selector_ = selector.fit(X, y)
        self.support_ = np.asarray(self.selector_.get_support(), dtype=bool)
        if not self.support_.any():
            raise ValueError("the selector kept no columns on these rows")
        return self

    def get_support(self):
        return self.support_

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]


def _set_inner_cv(selector, splits):
    """Gives the inner time-based splits to every member that cross-validates internally."""
    if hasattr(selector, "get_params") and "cv" in selector.get_params(deep=False):
        selector.set_params(cv=splits)
    for member in getattr(selector, "members", {}).values():   # Vote
        _set_inner_cv(member, splits)


# -- selectors compared in Notebook 3 ---------------------------------------------------------------

def _lr(**params):
    return LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **params)


def make_selector(kind, l1_C=0.1):
    """Unfitted selector: none, l1, rfe, forward or vote (2 of the 3 above)."""
    if kind == "none":
        return None
    if kind == "l1":        # embedded (course week 4): the columns the L1 penalty leaves alive
        return SelectFromModel(_lr(l1_ratio=1, solver="liblinear", C=l1_C), threshold=1e-8)
    if kind == "rfe":       # wrapper: RFE, with the number of columns chosen by the inner folds
        return RFECV(_lr(), step=1, min_features_to_select=5, scoring=SCORING)
    if kind == "forward":   # wrapper: forward selection, stops when AUC gains less than 0.001
        return SequentialFeatureSelector(_lr(), direction="forward", n_features_to_select="auto",
                                         tol=0.001, scoring=SCORING)
    if kind == "vote":      # Vote: a column is kept when 2 of the 3 selectors keep it
        return Vote({"l1": make_selector("l1", l1_C), "rfe": make_selector("rfe"),
                     "forward": make_selector("forward")}, minimum=2)
    raise ValueError(f"unknown selector: {kind}")


def make_selection(min_freq=0.0, redundancy=None, selector="none", l1_C=0.1, drop_noise=False, dates=None):
    """Unfitted pipeline: recipe preprocessing + the three selection steps.

    redundancy=None switches the redundancy filter off; drop_noise=True removes NOISE_COLS.
    `dates` (purchase_date by ID) is used for the inner folds of RFE and forward selection.
    """
    dates = load_dates() if dates is None else dates
    return Pipeline([
        ("prep", build_preprocessor().set_output(transform="pandas")),
        ("rare", RareDummyFilter(min_freq, drop=NOISE_COLS if drop_noise else ())),
        ("redundancy", FoldSelector(None if redundancy is None
                                    else CorrelationFilter(k=None, redundancy=redundancy))),
        ("select", FoldSelector(make_selector(selector, l1_C), inner_cv=TemporalFolds(dates, n_splits=3))),
    ])


# ==== Notebook 3, Section 6 ========================================================================

CHOSEN_SELECTION = {"min_freq": 0.05, "redundancy": 0.95, "selector": "none", "l1_C": 0.3, "drop_noise": True}


def build_selection(dates=None):
    """The pipeline with the options chosen in this notebook, unfitted."""
    return make_selection(**CHOSEN_SELECTION, dates=dates)
