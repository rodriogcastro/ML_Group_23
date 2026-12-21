"""Helpers for our EDA, will be reused in Data Preprocessing.

- Plot style: the colours and `apply_style()`, used by every notebook:
      from functions.project_helpers import *
      apply_style()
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

import matplotlib as mpl
import seaborn as sns
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

#------------------ Palette --------------------

__all__ = ["MAIN", "SECOND", "THIRD", "SLATE", "GRID", "TITLE", "SERIES",
           "SEQ_CMAP", "DIV_CMAP", "apply_style"]

MAIN = "#1F3B5C"     # dark blue: 1st series, training, class 0, models in general
SECOND = "#B85C17"   # dark orange: 2nd series, validation, class 1, highlight (e.g. the chosen model)
THIRD = "#4F6F95"    # medium blue: only when there are 3 series
SLATE = "#6E7F8D"    # baseline, reference lines (0.5, means), secondary text
GRID = "#D5DADE"     # grid and outlines
TITLE = "#112C47"    # plot titles
SERIES = [MAIN, SECOND, THIRD, SLATE]   # fixed order, never recycled

AXIS_TEXT = "#33404C"   # axis labels and spines
TICK_TEXT = "#55626D"   # tick labels

# heatmaps of values >= 0
SEQ_CMAP = LinearSegmentedColormap.from_list("group23_seq", ["#F2F5F8", "#7FA3C8", MAIN, TITLE])
# correlations (-1 to 1): always use vmin=-1, vmax=1
DIV_CMAP = LinearSegmentedColormap.from_list("group23_div", [SECOND, "#EEF0F2", MAIN])



_RC = {
    "axes.prop_cycle": cycler(color=SERIES),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": AXIS_TEXT,
    "axes.labelcolor": AXIS_TEXT,
    "axes.titlecolor": TITLE,
    "axes.titleweight": "bold",
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TICK_TEXT,
    "ytick.color": TICK_TEXT,
    "text.color": AXIS_TEXT,
    "legend.frameon": False,
    "image.cmap": "group23_seq",
}


def apply_style():
    """Sets the shared colours and style for matplotlib and seaborn."""
    if "group23_seq" not in mpl.colormaps:
        mpl.colormaps.register(SEQ_CMAP)
    if "group23_div" not in mpl.colormaps:
        mpl.colormaps.register(DIV_CMAP)
    sns.set_theme(style="whitegrid", palette=SERIES, rc=_RC)
    mpl.rcParams.update(_RC)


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
    """One  recorded cleaning decision: what, to which column, why, and how many rows."""
    column: str
    action: str
    reason: str
    rows_affected: int
    carries: dict | None = None


class CleaningLog:
    """A written record of the cleaning decisions made, in order."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.steps = []

    def record(
            self, column, action, reason, rows_affected, carries: dict | None = None):
        """Append one decision. Its reason may not be blank."""
        if not reason.strip():
            raise ValueError("every cleaning step needs a stated reason")
        self.steps.append(
            CleaningStep(column, action, reason, int(rows_affected), deepcopy(carries)))

    def records(self) -> list[dict]:
        """Return the log as plain dictionaries, ready for pd.DataFrame."""
        return [{
            "column": s.column, 
            "action": s.action, 
            "reason": s.reason,
            "rows_affected": s.rows_affected} 
        for s in self.steps
        ]

    def to_json(self, path):
        """Write the log, `carries` included, to `path`."""

        payload = {
            "dataset": self.dataset,
            "steps": [{**row, "carries": s.carries} for row, s in zip(self.records(), self.steps)]}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CleaningLog":
        """Read a log written by `to_json`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        log = cls(payload["dataset"])
        for s in payload["steps"]:
            log.record(s["column"], s["action"], s["reason"],
                       s["rows_affected"], s.get("carries"))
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