"""Preprocessing recipe shared by the group (notebooks 2, 3 and 4).

The clean (not transformed) data exported by Notebook 2 lives in ../data/clean.
Fit the preprocessor inside each cross-validation fold by putting it in a Pipeline:

    from recipe import build_preprocessor
    from validation import TemporalFolds, load_dates

    # round_trip: the floats are read back exactly as Notebook 2 wrote them
    X_train_clean = pd.read_csv("../data/clean/X_train_clean.csv", index_col=0, float_precision="round_trip")
    y_train = pd.read_csv("../data/clean/y_train.csv", index_col=0).squeeze("columns")

    pipe = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=5000))])
    cross_val_score(pipe, X_train_clean, y_train, cv=TemporalFolds(load_dates(), n_splits=5), scoring="roc_auc")

build_preprocessor() uses CHOSEN (Notebook 2, Section 10) and ENGINEERED_COLS (Notebook 2, Section 11).
The column lists below are fixed names, copied from what Notebook 2 computes on the
training set. Columns not listed (identifiers, 'purchase_date', the location or calendar
fields when they are not chosen, and the engineered features not kept) are dropped by the
ColumnTransformer.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

# always excluded: they work almost as customer identifiers
ID_LIKE_COLS = ["customer_id", "company_name", "address", "street"]
GEO_COLS = ["postal_code", "city", "municipality", "postal_area"]
CALENDAR_COLS = ["purchase_month", "purchase_weekday"]

# numeric columns used by the model (CONTINUOUS_COLS + BINARY_COLS, in the order of the data)
NUMERIC_COLS = [
    "total_payable", "gross_total", "net_total", "total_tax", "shipping_charges",
    "global_discount", "line_discount", "cost", "n_details", "invoice_count_current_purchase",
    "days_since_previous_purchase", "customer_tenure_days", "prior_purchase_count",
    "prior_total_spend", "prior_mean_purchase_value", "prior_std_purchase_value",
    "prior_min_purchase_value", "prior_max_purchase_value", "prior_mean_gap_days",
    "prior_std_gap_days", "purchase_count_30d", "spend_30d", "purchase_count_90d", "spend_90d",
    "purchase_count_180d", "spend_180d", "purchase_count_365d", "spend_365d", "random_noise",
    "customer_since_year", "has_island",
]

# continuous = more than 2 distinct values in the training set; binary columns are imputed, not scaled
CONTINUOUS_COLS = [c for c in NUMERIC_COLS if c != "has_island"]
BINARY_COLS = ["has_island"]

# categorical columns always encoded (location and calendar fields are optional)
CATEGORICAL_COLS = [
    "payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse",
    "document_series", "country_or_region", "commercial_region",
]

# log-transformed when scaling="log" (the chosen option): non-negative and right-skewed (skewness > 1)
# in the training set
LOG_COLS = [
    "total_payable", "gross_total", "net_total", "total_tax", "shipping_charges",
    "global_discount", "line_discount", "cost", "n_details", "invoice_count_current_purchase",
    "days_since_previous_purchase", "prior_purchase_count", "prior_total_spend",
    "prior_mean_purchase_value", "prior_std_purchase_value", "prior_min_purchase_value",
    "prior_max_purchase_value", "prior_mean_gap_days", "prior_std_gap_days",
    "purchase_count_30d", "spend_30d", "purchase_count_90d", "spend_90d",
    "purchase_count_180d", "spend_180d", "purchase_count_365d", "spend_365d",
    "customer_since_year",
]

# structural missing values: the value cannot exist when the customer has too few previous
# purchases (Notebook 2, Section 8). Only used by the "zero_structural" imputer, which is not chosen.
# (the engineered ratios are included: they are only used when they are in ENGINEERED_COLS)
STRUCTURAL_COLS = [
    "count_ratio_30_90", "spend_ratio_30_90", "repeat_rate_history", "value_vs_previous", "gap_cv",
    "prior_std_gap_days", "delay_index", "prior_mean_gap_days", "prior_std_purchase_value",
    "spend_ratio_90_365", "ticket_365_vs_usual", "count_ratio_90_365", "days_since_previous_purchase",
    "prior_mean_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value",
    "purchases_per_month", "spend_per_day", "value_vs_usual",
]

# engineered features kept by the Feature Engineering Benchmark (Notebook 2, Section 11): the groups with a mean
# above the baseline that are better in at least 4 of 5 folds (regularity, lifetime_rates, first_purchase).
# Binary ones are imputed but not scaled.
ENGINEERED_COLS = ["gap_cv", "purchases_per_month", "spend_per_day", "is_first_purchase"]
ENGINEERED_BINARY_COLS = ["has_discount", "has_shipping", "is_first_purchase"]

# options chosen by the Preprocessing Benchmark (Notebook 2, Section 10)
CHOSEN = {"scaling": "log", "missing_indicators": False, "num_imputer": "median",
          "cat_imputer": "missing", "keep_geo": False, "calendar": False}

RANDOM_STATE = 42


def log1p_nonnegative(x):
    return np.log1p(np.clip(x, 0, None))


def _as_frame(X):
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class _ColumnwiseMixin(OneToOneFeatureMixin):
    """Stores n_features_in_ / feature_names_in_, so get_feature_names_out works in a ColumnTransformer."""

    def _store_input(self, X):
        self.n_features_in_ = X.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)


class StructuralZeroImputer(_ColumnwiseMixin, TransformerMixin, BaseEstimator):
    """0 in the STRUCTURAL_COLS (the value cannot exist), training median in the other columns."""

    def __init__(self, structural_cols=None):
        self.structural_cols = structural_cols

    def fit(self, X, y=None):
        X = _as_frame(X).astype(float)
        self._store_input(X)
        structural = set(STRUCTURAL_COLS if self.structural_cols is None else self.structural_cols)
        medians = X.median().fillna(0)   # a column with no values at all is filled with 0
        self.fill_values_ = pd.Series([0.0 if c in structural else medians[c] for c in X.columns], index=X.columns)
        return self

    def transform(self, X):
        X = _as_frame(X).astype(float)
        return X.fillna(self.fill_values_).to_numpy()


class ScaledImputer(_ColumnwiseMixin, TransformerMixin, BaseEstimator):
    """StandardScaler, then a distance/model-based imputer, then back to the original units.

    KNN and iterative imputation depend on the scale of the columns, so they work on standardised
    values. The imputed values are converted back, so that the scaling option chosen afterwards
    (RobustScaler, StandardScaler or log) is applied to the same kind of values as with the other imputers.
    """

    def __init__(self, imputer=None):
        self.imputer = imputer

    def fit(self, X, y=None):
        X = _as_frame(X).astype(float)
        self._store_input(X)
        self.scaler_ = StandardScaler().fit(X)          # NaN are ignored in fit and kept in transform
        self.imputer_ = clone(self.imputer).fit(self.scaler_.transform(X))
        return self

    def transform(self, X):
        X = _as_frame(X).astype(float)
        return self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(X)))


class ProportionalImputer(_ColumnwiseMixin, TransformerMixin, BaseEstimator):
    """Fills each missing category with a label drawn from the training proportions of that column."""

    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state

    def fit(self, X, y=None):
        X = _as_frame(X)
        self._store_input(X)
        self.proportions_ = {c: X[c].dropna().value_counts(normalize=True) for c in X.columns}
        return self

    def transform(self, X):
        X = _as_frame(X).astype(object).copy()
        rng = np.random.default_rng(self.random_state)
        for c in X.columns:
            missing = X[c].isna()
            props = self.proportions_[c]
            if missing.any():
                X.loc[missing, c] = (rng.choice(props.index.to_numpy(), size=missing.sum(), p=props.to_numpy())
                                     if len(props) else "missing")
        return X


def make_num_imputer(kind="median", keep_empty_features=True):
    """Numeric imputer: median, mean, zero_structural, knn or iterative (unfitted)."""
    if kind in ("median", "mean"):
        return SimpleImputer(strategy=kind, keep_empty_features=keep_empty_features)
    if kind == "zero_structural":
        return StructuralZeroImputer()
    if kind == "knn":
        return ScaledImputer(KNNImputer(n_neighbors=5, keep_empty_features=True))
    if kind == "iterative":
        return ScaledImputer(IterativeImputer(random_state=RANDOM_STATE, max_iter=10, keep_empty_features=True))
    raise ValueError(f"unknown num_imputer: {kind}")


def make_cat_imputer(kind="missing"):
    """Categorical imputer: missing (explicit category), most_frequent or proportional (unfitted)."""
    if kind == "missing":
        return SimpleImputer(strategy="constant", fill_value="missing")
    if kind == "most_frequent":
        return SimpleImputer(strategy="most_frequent")
    if kind == "proportional":
        return ProportionalImputer(random_state=RANDOM_STATE)
    raise ValueError(f"unknown cat_imputer: {kind}")


def make_preprocessor(scaling="standard", missing_indicators=False, keep_geo=False, calendar=True,
                      num_imputer="median", cat_imputer="missing", engineered=()):
    """Builds the (unfitted) preprocessing ColumnTransformer for one combination of options.

    scaling: "standard", "robust", "log" (log1p + StandardScaler on LOG_COLS, StandardScaler on the
    other continuous columns) or "none" (imputes and encodes without scaling).
    engineered: engineered features to add (none by default; build_preprocessor() adds ENGINEERED_COLS).
    """
    categorical = CATEGORICAL_COLS + (GEO_COLS if keep_geo else []) + (CALENDAR_COLS if calendar else [])
    continuous = CONTINUOUS_COLS + [c for c in engineered if c not in ENGINEERED_BINARY_COLS]
    binary = BINARY_COLS + [c for c in engineered if c in ENGINEERED_BINARY_COLS]
    log_cols = [c for c in continuous if c in LOG_COLS] if scaling == "log" else []
    other_cols = [c for c in continuous if c not in log_cols]

    continuous_steps = [("impute", make_num_imputer(num_imputer))]
    if scaling != "none":
        continuous_steps.append(("scale", RobustScaler() if scaling == "robust" else StandardScaler()))

    steps = [
        ("continuous", Pipeline(continuous_steps), other_cols),
        ("binary", SimpleImputer(strategy="median"), binary),
        ("categorical", Pipeline([
            ("impute", make_cat_imputer(cat_imputer)),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
        ]), categorical),
    ]
    if log_cols:
        steps.append(("log", Pipeline([
            ("impute", make_num_imputer(num_imputer, keep_empty_features=False)),
            ("log", FunctionTransformer(log1p_nonnegative, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), log_cols))
    if missing_indicators:
        steps.append(("missing", MissingIndicator(features="missing-only", error_on_new=False),
                      NUMERIC_COLS + list(engineered)))
    # plain column names (e.g. 'random_noise', 'payment_type_missing') in get_feature_names_out()
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def build_preprocessor():
    """The preprocessor with the options and engineered features chosen in Notebook 2, unfitted."""
    return make_preprocessor(**CHOSEN, engineered=ENGINEERED_COLS)
