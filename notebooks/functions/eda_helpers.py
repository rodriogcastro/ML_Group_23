"""Helpers of the exploratory analysis (Notebook 1), reused in Notebook 2.

- `short` and `tidy` shorten column names and category labels for the plots.
- `CleaningLog` records each cleaning decision of Notebook 1 and saves it as
  JSON. 
- `apply_log` reads the decisions back and applies them, so Notebook 2 cleans
  the training and test sets with the rules decided in Notebook 1.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


# ---------------- Plot labels ----------------

SHORT = {"invoice_count_current_purchase": "invoice_count_current",
         "days_since_previous_purchase": "days_since_previous",
         "prior_mean_purchase_value": "prior_mean_value",
         "prior_std_purchase_value": "prior_std_value",
         "prior_min_purchase_value": "prior_min_value",
         "prior_max_purchase_value": "prior_max_value"}

def short(column):
    """Shorter name of a column for the axes; other columns keep their name."""
    return SHORT.get(column, column)


# words of the anonymised category names that add nothing to an axis label
_LABEL_NOISE = ["Maybe Tomorrow ", "Decorative Dashboard ", ": We Will See Later",
                ": Land of The Final Version", "Final Excel ", "Ctrl Z "]

def tidy(level):
    """Shorter label of a category for the axes."""
    text = str(level)
    for noise in _LABEL_NOISE:
        text = text.replace(noise, "")
    return text


# ---------------- Cleaning log ----------------

@dataclass(frozen=True)
class CleaningStep:
    """One cleaning decision: what, to which column, why, and how many rows."""
    column: str
    action: str
    reason: str
    rows_affected: int
    carries: dict | None = None


class CleaningLog:
    """The cleaning decisions of a notebook, in order. It records them; it does not clean."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.steps = []

    def record(self, column, action, reason, rows_affected, carries=None):
        """Add one decision. Its reason may not be blank."""
        if not reason.strip():
            raise ValueError("every cleaning step needs a stated reason")
        # deepcopy: changing the dictionary afterwards does not change the log
        self.steps.append(CleaningStep(column, action, reason, int(rows_affected), deepcopy(carries)))

    def records(self):
        """One dictionary per step, without `carries`, ready for pd.DataFrame."""
        return [{"column": s.column, "action": s.action, "reason": s.reason,
                 "rows_affected": s.rows_affected} for s in self.steps]

    def to_json(self, path):
        """Write the log, `carries` included, to `path`."""
        payload = {"dataset": self.dataset,
                   "steps": [{**row, "carries": s.carries} for row, s in zip(self.records(), self.steps)]}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Read a log written by `to_json`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        log = cls(payload["dataset"])
        for s in payload["steps"]:
            log.record(s["column"], s["action"], s["reason"], s["rows_affected"], s.get("carries"))
        return log

    def __len__(self):
        return len(self.steps)


def apply_log(df, log, *, drop_rows=True, replace_values=True):
    """Apply the decisions of `log` to a copy of `df`.

    drop_rows       remove the rows the log removes (empty rows, duplicates).
                    Use False for the test set: every test row needs a prediction.
    replace_values  turn the invalid values the log names into NaN.
    """
    df = df.copy()
    for step in log.steps:
        plan = step.carries
        if plan is None:                      # a step recorded for the reader only
            continue
        if "drop_rows_missing" in plan:
            if drop_rows:
                df = df[df[plan["drop_rows_missing"]].notna()]
        elif plan.get("drop_duplicates"):
            if drop_rows:
                df = df[~df.duplicated()]
        elif "to_missing" in plan:
            if replace_values:
                df[step.column] = df[step.column].mask(df[step.column].isin(plan["to_missing"]))
        elif plan.get("negative_to_missing"):
            if replace_values:
                df[step.column] = df[step.column].mask(df[step.column] < 0)
        else:
            raise ValueError(f"no rule to apply the step on {step.column!r}: {plan}")
    return df