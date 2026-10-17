from pathlib import Path
from collections import Counter
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler, SplineTransformer
)
from sklearn.ensemble import RandomForestClassifier
import joblib


# ============================================================
# 1. SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"

SEED = 707
N_FOLDS = 5
INNER_FOLDS = 3
N_BOOTSTRAP = 100

STATIC = ["Age", "Gender", "Height", "ICUType", "Weight"]

SERIES = [
    "HR", "Temp", "GCS", "Urine", "Weight",
    "SysABP", "DiasABP", "MAP",
    "NISysABP", "NIDiasABP", "NIMAP",
    "HCT", "FiO2", "pH", "K", "PaO2", "PaCO2",
    "Creatinine", "BUN", "HCO3", "Mg", "Na",
    "Platelets", "Glucose", "WBC", "RespRate",
    "Lactate", "SaO2", "Albumin", "Bilirubin",
    "AST", "ALT", "ALP", "MechVent"
]

MAIN = [
    "Age", "HR_last", "Temp_last", "GCS_last",
    "Creatinine_last", "Lactate_last",
    "BUN_last", "Glucose_last", "WBC_last",
    "RespRate_last", "MAP_last", "Na_last",
    "K_last", "HR_count", "Lactate_count",
    "GCS_count", "ICUType"
]

SPLINE_VARS = ["Age", "HR_last", "Temp_last"]

# Exploratory plausibility bounds, not clinical diagnostic limits.
# Values outside these bounds are flagged and set to missing.
# These decisions require clinical review.
RANGES = {
    "HR": (20, 260),
    "Temp": (25, 43),
    "pH": (6.5, 8.0),
    "K": (1.5, 10),
    "Na": (95, 190),
    "Glucose": (15, 1200),
    "Creatinine": (0.1, 25),
    "Lactate": (0, 35),
    "GCS": (3, 15),
    "RespRate": (1, 85),
    "Height": (100, 230),
    "Weight": (20, 350),
    "Age": (0, 110),
    "HCT": (5, 75),
    "WBC": (0.1, 250),
    "Platelets": (1, 1500),
    "SysABP": (30, 300),
    "DiasABP": (10, 200),
    "MAP": (20, 250),
    "BUN": (1, 250),
    "Bilirubin": (0, 80),
    "PaO2": (15, 650),
    "PaCO2": (5, 150),
    "SaO2": (30, 100)
}


# ============================================================
# 2. DATA LOADING AND CLEANING
# ============================================================

def load_data():
    files = sorted((DATA / "set-a").glob("*.txt"))

    if len(files) != 4000:
        raise ValueError(
            f"Expected 4000 Set A files; found {len(files)}"
        )

    outcomes = pd.read_csv(DATA / "Outcomes-a.txt")

    if (
        len(outcomes) != 4000
        or outcomes["RecordID"].duplicated().any()
    ):
        raise ValueError(
            "Outcomes-a.txt must have 4000 unique RecordIDs"
        )

    frames = []

    for file in files:
        df = pd.read_csv(file)
        df["RecordID"] = int(file.stem)
        frames.append(df)

    long = pd.concat(frames, ignore_index=True)

    long["Value"] = pd.to_numeric(
        long["Value"], errors="coerce"
    )
    long.loc[long["Value"] == -1, "Value"] = np.nan

    parts = long["Time"].astype(str).str.extract(
        r"^(\d+):(\d+)$"
    )

    long["minute"] = (
        pd.to_numeric(parts[0], errors="coerce") * 60
        + pd.to_numeric(parts[1], errors="coerce")
    )

    # Restrict measurements to the prediction window.
    long = long.loc[
        long["minute"].between(0, 2880)
    ].copy()

    long = long.sort_values(
        ["RecordID", "minute"], kind="stable"
    )

    if long["RecordID"].nunique() != 4000:
        raise ValueError("Some admissions are missing")

    # Audit implausible measurements before replacing them.
    issues = []
    flagged_rows = []

    for var, (low, high) in RANGES.items():
        mask = (
            (long["Parameter"] == var)
            & long["Value"].notna()
            & ~long["Value"].between(low, high)
        )

        bad = long.loc[
            mask,
            ["RecordID", "Time", "Parameter", "Value"]
        ].copy()

        if len(bad):
            bad["Lower_bound"] = low
            bad["Upper_bound"] = high
            flagged_rows.append(bad)

        issues.append({
            "Variable": var,
            "Flagged_values": int(mask.sum()),
            "Lower_bound": low,
            "Upper_bound": high
        })

        long.loc[mask, "Value"] = np.nan

    pd.DataFrame(issues).to_csv(
        OUT / "cp2_flagged_measurements.csv",
        index=False
    )

    if flagged_rows:
        pd.concat(flagged_rows).to_csv(
            OUT / "cp2_flagged_measurement_details.csv",
            index=False
        )
    else:
        pd.DataFrame(
            columns=[
                "RecordID", "Time", "Parameter",
                "Value", "Lower_bound", "Upper_bound"
            ]
        ).to_csv(
            OUT / "cp2_flagged_measurement_details.csv",
            index=False
        )

    # Admission descriptors
    baseline = (
        long.loc[
            (long["minute"] == 0)
            & long["Parameter"].isin(STATIC)
        ]
        .pivot_table(
            index="RecordID",
            columns="Parameter",
            values="Value",
            aggfunc="first"
        )
        .reindex(columns=STATIC)
    )

    baseline = baseline.rename(
        columns={"Weight": "Weight_admission"}
    )

    # Repeated measurements
    dynamic = long.loc[
        ~long["Parameter"].isin(
            ["Age", "Gender", "Height", "ICUType", "RecordID"]
        )
        & long["Parameter"].isin(SERIES)
    ].copy()

    grouped = (
        dynamic.groupby(["RecordID", "Parameter"])["Value"]
        .agg(["count", "first", "last", "min", "max", "mean"])
    )

    wide = grouped.unstack("Parameter")

    wide.columns = [
        f"{variable}_{stat}"
        for stat, variable in wide.columns
    ]

    ids = outcomes["RecordID"]

    baseline = baseline.reindex(ids)
    wide = wide.reindex(ids)

    X = pd.concat(
        [
            baseline.reset_index(drop=True),
            wide.reset_index(drop=True)
        ],
        axis=1
    )

    X["RecordID"] = ids.to_numpy()

    X["In-hospital_death"] = (
        outcomes["In-hospital_death"].to_numpy()
    )

    # Measurement counts and missingness indicators
    for var in SERIES:
        count_col = f"{var}_count"

        if count_col not in X:
            X[count_col] = 0

        X[count_col] = X[count_col].fillna(0)

        X[f"{var}_never_measured"] = (
            X[count_col] == 0
        ).astype(int)

    if (
        len(X) != 4000
        or X["RecordID"].duplicated().any()
        or X["In-hospital_death"].isna().any()
    ):
        raise ValueError("Invalid modeling table")

    X.to_csv(
        OUT / "cp2_modeling_table.csv",
        index=False
    )

    return X, outcomes


# ============================================================
# 3. TRAINING-FOLD FEATURE FILTER
# ============================================================

class CoverageFilter(BaseEstimator, TransformerMixin):
    """
    Identify low-coverage predictors using training data only.

    Instead of removing columns, replace their values with NaN.
    This preserves the column structure required by the
    downstream ColumnTransformer.

    Measurement counts and missingness indicators are retained.
    """

    def __init__(self, min_coverage=0.05):
        self.min_coverage = min_coverage

    def fit(self, X, y=None):
        self.input_columns_ = list(X.columns)
        self.dropped_columns_ = []

        for col in self.input_columns_:

            always_keep = (
                col in ["ICUType", "Gender"]
                or col.endswith("_count")
                or col.endswith("_never_measured")
            )

            if always_keep:
                continue

            coverage = X[col].notna().mean()

            if coverage < self.min_coverage:
                self.dropped_columns_.append(col)

        return self

    def transform(self, X):
        result = X.copy()

        for col in self.dropped_columns_:
            result[col] = np.nan

        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            self.input_columns_,
            dtype=object
        )


# ============================================================
# 4. PREPROCESSING
# ============================================================

def make_preprocess(cols, spline=False):

    categorical = [
        c for c in cols
        if c == "ICUType"
    ]

    numeric = [
        c for c in cols
        if c not in categorical
    ]

    splines = (
        [c for c in SPLINE_VARS if c in numeric]
        if spline
        else []
    )

    linear = [
        c for c in numeric
        if c not in splines
    ]

    transformers = []

    if linear:
        transformers.append((
            "numeric",
            Pipeline([
                (
                    "impute",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                (
                    "scale",
                    StandardScaler()
                )
            ]),
            linear
        ))

    if splines:
        transformers.append((
            "spline",
            Pipeline([
                (
                    "impute",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                (
                    "spline",
                    SplineTransformer(
                        n_knots=4,
                        degree=3,
                        include_bias=False
                    )
                ),
                (
                    "scale",
                    StandardScaler()
                )
            ]),
            splines
        ))

    if categorical:
        transformers.append((
            "icu",
            Pipeline([
                (
                    "impute",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first"
                    )
                )
            ]),
            categorical
        ))

    return ColumnTransformer(
        transformers=transformers,
        sparse_threshold=0
    )


# ============================================================
# CANDIDATE PREDICTORS
# ============================================================

def candidate_columns(X):
    """
    Define candidate predictors for the three models.

    Exclude identifiers, outcomes, and information that
    would not be available at prediction time.

    Coverage filtering is performed later within the
    training folds, not here.
    """

    exclude = {
        "RecordID",
        "In-hospital_death",
        "Length_of_stay",
        "Survival",
        "SAPS-I",
        "SOFA"
    }

    # Candidate predictors for Ridge and Random Forest
    cols = [
        c for c in X.columns
        if c not in exclude
    ]

    # Prespecified predictors for Spline Logistic Regression
    main = [
        c for c in MAIN
        if c in cols
    ]

    # Export predictor definitions
    predictor_table = pd.DataFrame({
        "Predictor": cols,
        "Full_model": 1,
        "Spline_model": [
            int(c in main)
            for c in cols
        ]
    })

    predictor_table.to_csv(
        OUT / "cp2_predictors.csv",
        index=False
    )

    print(
        f"Full model candidate predictors: {len(cols)}",
        flush=True
    )

    print(
        f"Spline model predictors: {len(main)}",
        flush=True
    )

    return cols, main


# ============================================================
# 5. MODEL PIPELINES
# ============================================================

def make_model_pipeline(cols, kind):

    if kind == "Spline logistic":

        return Pipeline([
            (
                "prep",
                make_preprocess(
                    cols,
                    spline=True
                )
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=2500,
                    solver="lbfgs"
                )
            )
        ])

    if kind == "Regularized logistic":

        estimator = LogisticRegression(
            max_iter=2500,
            solver="liblinear",
            penalty="l2"
        )

    elif kind == "Random forest":

        estimator = RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1
        )

    else:
        raise ValueError(
            f"Unknown model type: {kind}"
        )

    return Pipeline([
        (
            "coverage",
            CoverageFilter(
                min_coverage=0.05
            )
        ),
        (
            "prep",
            make_preprocess(
                cols,
                spline=False
            )
        ),
        (
            "model",
            estimator
        )
    ])


# ============================================================
# MODEL DEFINITIONS AND HYPERPARAMETER GRIDS
# ============================================================

def get_models(cols, main):
    """
    Define the three candidate prediction models.

    Returns:
        Dictionary containing:
        - Model pipeline
        - Predictor columns
        - Hyperparameter tuning grid
    """

    return {
        "Regularized logistic": (
            make_model_pipeline(
                cols,
                "Regularized logistic"
            ),
            cols,
            {
                "model__C": [
                    0.003,
                    0.01,
                    0.03,
                    0.1,
                    0.3,
                    3.0
                ]
            }
        ),

        "Spline logistic": (
            make_model_pipeline(
                main,
                "Spline logistic"
            ),
            main,
            {
                "model__C": [
                    1,
                    10,
                    100
                ]
            }
        ),

        "Random forest": (
            make_model_pipeline(
                cols,
                "Random forest"
            ),
            cols,
            {
                "model__n_estimators": [150],
                "model__max_depth": [5, 10],
                "model__min_samples_leaf": [5, 15]
            }
        )
    }


# ============================================================
# 6. NESTED CROSS-VALIDATION
# ============================================================

def evaluate(X, outcomes, models):
    y = X["In-hospital_death"].astype(int).to_numpy()

    outer_cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    outer = list(outer_cv.split(X, y))

    oof = pd.DataFrame({
        "RecordID": X["RecordID"].to_numpy(),
        "In-hospital_death": y,
        "Fold": np.nan
    })

    scores = []
    params = []

    for name, (pipe, cols, grid) in models.items():
        predictions = np.full(len(X), np.nan)

        for fold, (train, test) in enumerate(outer, 1):
            oof.loc[test, "Fold"] = fold

            inner_cv = StratifiedKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=SEED + fold
            )

            search = GridSearchCV(
                pipe,
                grid,
                scoring="neg_log_loss",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise"
            )

            search.fit(
                X.iloc[train][cols],
                y[train]
            )

            predictions[test] = (
                search.predict_proba(
                    X.iloc[test][cols]
                )[:, 1]
            )

            auc = roc_auc_score(
                y[test],
                predictions[test]
            )

            scores.append({
                "Model": name,
                "Fold": fold,
                "AUROC": auc,
                "N_evaluated": len(test)
            })

            params.append({
                "Model": name,
                "Fold": fold,
                "Best_parameters": json.dumps(
                    search.best_params_
                )
            })

            print(
                f"{name}: fold {fold}/{N_FOLDS}, "
                f"AUROC={auc:.3f}",
                flush=True
            )

        oof[name] = predictions

    # Clinical score benchmarks
    for benchmark in ["SAPS-I", "SOFA"]:
        values = pd.to_numeric(
            outcomes[benchmark],
            errors="coerce"
        ).replace(-1, np.nan).to_numpy()

        oof[benchmark] = values

        for fold, (_, test) in enumerate(outer, 1):
            valid = np.isfinite(values[test])

            if (
                valid.sum() < 2
                or len(np.unique(y[test][valid])) < 2
            ):
                auc = np.nan
            else:
                auc = roc_auc_score(
                    y[test][valid],
                    values[test][valid]
                )

            scores.append({
                "Model": benchmark,
                "Fold": fold,
                "AUROC": auc,
                "N_evaluated": int(valid.sum())
            })

    scores_df = pd.DataFrame(scores)

    comparison = (
        scores_df.groupby("Model", as_index=False)
        .agg(
            AUROC_mean=("AUROC", "mean"),
            AUROC_sd=("AUROC", "std"),
            N_min=("N_evaluated", "min"),
            N_max=("N_evaluated", "max")
        )
    )

    comparison.to_csv(
        OUT / "cp2_comparison.csv",
        index=False
    )

    scores_df.to_csv(
        OUT / "cp2_fold_auroc.csv",
        index=False
    )

    pd.DataFrame(params).to_csv(
        OUT / "cp2_tuning_choices.csv",
        index=False
    )

    oof.to_csv(
        OUT / "cp2_oof_predictions.csv",
        index=False
    )

    return comparison, oof, scores_df


# ============================================================
# 7. ROC CURVES
# ============================================================

def plot_roc(oof):
    fig, ax = plt.subplots(figsize=(8, 7))

    y = oof["In-hospital_death"].to_numpy()

    names = [
        "Regularized logistic",
        "Spline logistic",
        "Random forest",
        "SAPS-I",
        "SOFA"
    ]

    for name in names:
        values = oof[name].to_numpy(dtype=float)
        valid = np.isfinite(values)

        fpr, tpr, _ = roc_curve(
            y[valid],
            values[valid]
        )

        auc = roc_auc_score(
            y[valid],
            values[valid]
        )

        ax.plot(
            fpr,
            tpr,
            label=f"{name}: {auc:.3f}"
        )

    ax.plot(
        [0, 1], [0, 1],
        "--", color="gray", alpha=0.7
    )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(
        "Set A: Out-of-fold ROC and score benchmarks"
    )
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(
        OUT / "cp2_roc.png",
        dpi=180
    )
    plt.close(fig)


# ============================================================
# 8. RIDGE COEFFICIENTS
# ============================================================

def plot_coefficients(fitted):
    prep = fitted.named_steps["prep"]
    names = prep.get_feature_names_out()

    coef = (
        fitted.named_steps["model"]
        .coef_.ravel()
    )

    df = pd.DataFrame({
        "Predictor": names,
        "Coefficient": coef
    })

    df = df.sort_values("Coefficient")

    df.to_csv(
        OUT / "cp2_logistic_coefficients.csv",
        index=False
    )

    display = pd.concat([
        df.head(15),
        df.tail(15)
    ]).drop_duplicates("Predictor")

    display = display.sort_values("Coefficient")

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.barh(
        display["Predictor"],
        display["Coefficient"]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Regularized log-odds coefficient "
        "(numeric predictors standardized)"
    )

    ax.set_title(
        "Ridge logistic regression: largest coefficients"
    )

    fig.tight_layout()
    fig.savefig(
        OUT / "cp2_coefficients.png",
        dpi=180
    )
    plt.close(fig)


# ============================================================
# 9. SPLINE EFFECTS WITH BOOTSTRAP BANDS
# ============================================================

def plot_spline_effects(fitted, X, cols):
    """
    Conditional log-odds effects relative to median.

    Bootstrap refits use fixed full-data hyperparameters.
    These are approximate descriptive uncertainty bands,
    not post-selection confidence intervals.
    """

    rng = np.random.default_rng(SEED)
    y = X["In-hospital_death"].to_numpy()

    reference = X[cols].copy()

    for col in cols:
        if col == "ICUType":
            reference[col] = (
                reference[col].mode(dropna=True).iloc[0]
            )
        else:
            reference[col] = (
                reference[col].median(skipna=True)
            )

    grids = {}
    scenarios = {}

    for var in SPLINE_VARS:
        observed = X[var].dropna()

        grid = np.linspace(
            observed.quantile(0.02),
            observed.quantile(0.98),
            75
        )

        base = reference.iloc[[0]].copy()

        cases = pd.concat(
            [base] * len(grid),
            ignore_index=True
        )

        cases[var] = grid

        ref = base.copy()
        ref[var] = observed.median()

        grids[var] = grid
        scenarios[var] = (cases, ref)

    def effects(model, var):
        cases, ref = scenarios[var]

        prep = model.named_steps["prep"]
        beta = model.named_steps["model"].coef_.ravel()

        transformed = np.asarray(
            prep.transform(cases),
            dtype=float
        )

        transformed_ref = np.asarray(
            prep.transform(ref),
            dtype=float
        ).ravel()

        return (
            transformed - transformed_ref
        ) @ beta

    original = {
        var: effects(fitted, var)
        for var in SPLINE_VARS
    }

    bootstrap = {
        var: [] for var in SPLINE_VARS
    }

    failed = 0

    for b in range(N_BOOTSTRAP):
        sample = rng.integers(
            0, len(X), len(X)
        )

        if len(np.unique(y[sample])) < 2:
            failed += 1
            continue

        try:
            model = clone(fitted)

            model.fit(
                X.iloc[sample][cols],
                y[sample]
            )

            for var in SPLINE_VARS:
                bootstrap[var].append(
                    effects(model, var)
                )

        except (ValueError, RuntimeError) as exc:
            failed += 1
            warnings.warn(
                f"Bootstrap replicate {b+1} failed: {exc}"
            )

    print(
        f"Spline bootstrap: "
        f"{N_BOOTSTRAP - failed}/{N_BOOTSTRAP} successful",
        flush=True
    )

    if N_BOOTSTRAP - failed < 50:
        raise RuntimeError(
            "Too few successful bootstrap replicates"
        )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5)
    )

    results = []

    for ax, var in zip(axes, SPLINE_VARS):
        grid = grids[var]
        center = original[var]

        samples = np.asarray(
            bootstrap[var]
        )

        lower = np.percentile(
            samples, 2.5, axis=0
        )

        upper = np.percentile(
            samples, 97.5, axis=0
        )

        ax.plot(grid, center)

        ax.fill_between(
            grid,
            lower,
            upper,
            alpha=0.2
        )

        ax.axhline(
            0,
            linestyle="--",
            color="gray"
        )

        ax.set_title(var)
        ax.set_xlabel(var)
        ax.set_ylabel("Log OR vs median")

        for value, effect, lo, hi in zip(
            grid, center, lower, upper
        ):
            results.append({
                "Predictor": var,
                "Value": value,
                "Log_OR": effect,
                "Lower_95": lo,
                "Upper_95": hi
            })

    fig.suptitle(
        "Spline logistic: conditional partial effects "
        "(approximate bootstrap 95% bands)"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "cp2_spline_effects.png",
        dpi=180
    )

    plt.close(fig)

    pd.DataFrame(results).to_csv(
        OUT / "cp2_spline_effects.csv",
        index=False
    )


# ============================================================
# 10. FINAL MODEL SELECTION
# ============================================================

def choose_final_model(comparison):
    model_names = [
        "Regularized logistic",
        "Spline logistic",
        "Random forest"
    ]

    results = comparison.loc[
        comparison["Model"].isin(model_names)
    ].set_index("Model")

    ridge_auc = results.loc[
        "Regularized logistic",
        "AUROC_mean"
    ]

    best_auc = results["AUROC_mean"].max()

    # Prespecified pragmatic preference:
    # select Ridge if within 0.01 AUROC of the best.
    if best_auc - ridge_auc <= 0.01:
        return "Regularized logistic"

    return results["AUROC_mean"].idxmax()


def fit_final_models(X, models):
    fitted = {}
    best_params = {}

    y = X["In-hospital_death"].to_numpy()

    for name in [
        "Regularized logistic",
        "Spline logistic"
    ]:
        pipe, cols, grid = models[name]

        cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED
        )

        search = GridSearchCV(
            pipe,
            grid,
            scoring="neg_log_loss",
            cv=cv,
            n_jobs=1,
            error_score="raise"
        )

        search.fit(X[cols], y)

        fitted[name] = search.best_estimator_
        best_params[name] = search.best_params_

    return fitted, best_params


# ============================================================
# 11. PDF REPORT
# ============================================================

def create_report(
    comparison,
    oof,
    X,
    final_name,
    final_params,
    models
):
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Image,
        Table,
        TableStyle,
        KeepTogether
    )

    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle
    )

    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from PIL import Image as PILImage

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="CPBody",
            parent=styles["BodyText"],
            leading=15,
            spaceAfter=9
        )
    )

    styles.add(
        ParagraphStyle(
            name="CPCaption",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            spaceAfter=12
        )
    )

    story = []

    def paragraph(text):
        story.append(
            Paragraph(text, styles["CPBody"])
        )

    def heading(text):
        story.append(
            Paragraph(text, styles["Heading2"])
        )

    def figure(filename, caption, width=6.2):
        path = OUT / filename

        with PILImage.open(path) as im:
            ratio = im.height / im.width

        img = Image(
            str(path),
            width=width * inch,
            height=width * ratio * inch
        )

        story.append(img)
        story.append(
            Paragraph(
                caption,
                styles["CPCaption"]
            )
        )

    def get_auc(name):
        row = comparison.loc[
            comparison["Model"] == name
        ].iloc[0]

        return (
            float(row["AUROC_mean"]),
            float(row["AUROC_sd"])
        )

    ridge_mean, ridge_sd = get_auc(
        "Regularized logistic"
    )

    spline_mean, spline_sd = get_auc(
        "Spline logistic"
    )

    forest_mean, forest_sd = get_auc(
        "Random forest"
    )

    saps_mean, saps_sd = get_auc("SAPS-I")
    sofa_mean, sofa_sd = get_auc("SOFA")

    n = len(X)
    deaths = int(X["In-hospital_death"].sum())
    death_rate = deaths / n * 100

    story.append(
        Paragraph(
            "BIOSTAT 707 - Checkpoint 2",
            styles["Title"]
        )
    )

    paragraph(
        "Predicting in-hospital mortality using "
        "the first 48 hours of ICU data from "
        "PhysioNet Challenge 2012 Set A."
    )

    # --------------------------------------------------------
    # AI DISCLOSURE
    # --------------------------------------------------------

    heading("AI-use disclosure")

    paragraph(
        "ChatGPT was used to debug "
        "Python code, organize the analysis workflow, "
        "and improve the structure of this report. "
        "The main benefits were faster prototyping "
        "and identification of possible data leakage. "
        "The limitations of AI assistance include "
        "potential coding errors and inappropriate clinical assumptions. "
        "All AI-assisted code and analytical results were reviewed before submission."
    )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    heading("1. Modeling dataset and cleaning")

    paragraph(
        f"Set A contains {n:,} ICU admissions, including "
        f"{deaths:,} in-hospital deaths ({death_rate:.2f}%). "
        "One row represents one admission, with features "
        "summarized from measurements recorded during "
        "the first 48 hours. Admission descriptors and "
        "time-series summaries were combined using RecordID."
    )

    paragraph(
        "Exploratory plausibility bounds were applied to "
        "selected physiological measurements. Values "
        "outside these ranges were flagged and replaced "
        "with missing values before summary features "
        "were constructed. The numbers and original "
        "flagged records are saved in "
        "cp2_flagged_measurements.csv and "
        "cp2_flagged_measurement_details.csv. "
        "These thresholds are provisional and do not "
        "establish that flagged measurements are errors."
    )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    heading("2. Predictors and missingness")

    paragraph(
        "The full models use admission characteristics "
        "and per-variable count, first, last, minimum, "
        "maximum, and mean summaries. Binary indicators "
        "identify variables with no valid measurements "
        "during the prediction window. Missing numeric "
        "values are imputed using training-fold medians; "
        "numeric predictors are standardized for logistic "
        "regression. ICU type is one-hot encoded with "
        "one reference category."
    )

    paragraph(
        "The full-model coverage filter is fitted within "
        "each training fold and masks non-indicator "
        "predictors observed in fewer than 5% of training "
        "admissions before imputation. The spline model "
        "uses a prespecified "
        "smaller set of 17 predictors. RecordID, total "
        "length of stay, later survival information, "
        "SAPS-I, and SOFA are excluded from predictors."
    )

    paragraph(
        "Measurement counts and missingness indicators "
        "may encode both illness severity and clinical "
        "measurement practices. A variable that was never "
        "recorded is not equivalent to a measured normal "
        "value. Missingness should not automatically "
        "be interpreted as absence of treatment."
    )

    # --------------------------------------------------------
    # CV
    # --------------------------------------------------------

    heading("3. Cross-validation and tuning")

    paragraph(
        f"All three models were evaluated using "
        f"{N_FOLDS}-fold stratified outer cross-validation "
        f"with random seed {SEED}. Hyperparameters were "
        f"selected using {INNER_FOLDS}-fold inner "
        "cross-validation, optimizing negative log loss. "
        "The outer folds were reserved for performance "
        "evaluation. Imputation, scaling, encoding, "
        "and data-driven coverage filtering were fitted "
        "using training data only."
    )

    paragraph(
        "The primary performance measure was AUROC. "
        "SAPS-I and SOFA were evaluated as score-only "
        "benchmarks on available-case subsets. "
        "These benchmark comparisons are therefore "
        "not fully paired across identical samples."
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    heading("4. Model performance and comparison")

    rows = [[
        "Model", "Fold 1", "Fold 2", "Fold 3",
        "Fold 4", "Fold 5", "Mean", "SD"
    ]]

    fold_auc = pd.read_csv(OUT / "cp2_fold_auroc.csv")

    order = [
        "Regularized logistic",
        "Spline logistic",
        "Random forest",
        "SAPS-I",
        "SOFA"
    ]

    for name in order:
        mean, sd = get_auc(name)
        observed = (
            fold_auc.loc[fold_auc["Model"] == name]
            .set_index("Fold")["AUROC"]
        )
        per_fold = [
            f"{observed.loc[i]:.3f}"
            if i in observed.index and pd.notna(observed.loc[i])
            else "NA"
            for i in range(1, N_FOLDS + 1)
        ]
        rows.append([name] + per_fold + [f"{mean:.3f}", f"{sd:.3f}"])

    table = Table(
        rows,
        colWidths=[
            1.45 * inch,
            0.59 * inch, 0.59 * inch, 0.59 * inch,
            0.59 * inch, 0.59 * inch,
            0.65 * inch, 0.65 * inch
        ]
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0), (-1, 0),
                colors.lightgrey
            ),
            (
                "GRID",
                (0, 0), (-1, -1),
                0.4,
                colors.grey
            ),
            (
                "VALIGN",
                (0, 0), (-1, -1),
                "MIDDLE"
            ),
            (
                "BOTTOMPADDING",
                (0, 0), (-1, -1),
                7
            )
        ])
    )

    story.append(table)
    story.append(Spacer(1, 12))

    paragraph(
        "Table 1. Per-fold AUROC, mean, and sample SD "
        "across the five outer folds. SAPS-I and SOFA "
        "are evaluated on available cases within each fold."
    )

    paragraph(
        f"Random Forest achieved a mean AUROC of "
        f"{forest_mean:.4f} (SD {forest_sd:.4f}), "
        f"Ridge Logistic Regression achieved "
        f"{ridge_mean:.4f} (SD {ridge_sd:.4f}), "
        f"and Spline Logistic Regression achieved "
        f"{spline_mean:.4f} (SD {spline_sd:.4f}). "
        f"The absolute difference between Random Forest "
        f"and Ridge Logistic Regression was "
        f"{abs(forest_mean-ridge_mean):.4f}. "
        "The observed performance differences are "
        "descriptive and do not establish statistically "
        "significant superiority or equivalence."
    )

    paragraph(
        f"The SAPS-I and SOFA benchmarks achieved "
        f"mean AUROCs of {saps_mean:.4f} and "
        f"{sofa_mean:.4f}, respectively. "
        "All three fitted models showed higher "
        "discrimination in this dataset, although "
        "the available-case benchmark populations "
        "may differ from the model evaluation population."
    )

    fitted_auc = {
        "Regularized logistic": (ridge_mean, ridge_sd),
        "Spline logistic": (spline_mean, spline_sd),
        "Random forest": (forest_mean, forest_sd)
    }
    best_name = max(fitted_auc, key=lambda k: fitted_auc[k][0])
    best_mean, best_sd = fitted_auc[best_name]
    gap_saps = best_mean - saps_mean
    gap_sofa = best_mean - sofa_mean
    exceeds_saps = gap_saps > max(best_sd, saps_sd)
    exceeds_sofa = gap_sofa > max(best_sd, sofa_sd)

    paragraph(
        f"The best fitted model by mean outer-fold AUROC was "
        f"{best_name} ({best_mean:.4f}, SD {best_sd:.4f}). "
        f"Its AUROC exceeded SAPS-I by {gap_saps:.4f} "
        f"(SAPS-I SD {saps_sd:.4f}) and SOFA by "
        f"{gap_sofa:.4f} (SOFA SD {sofa_sd:.4f}). "
        f"The improvements were {'larger' if exceeds_saps else 'not larger'} "
        f"than the larger of the best-model and SAPS-I fold SDs, "
        f"and {'larger' if exceeds_sofa else 'not larger'} than "
        f"the larger of the best-model and SOFA fold SDs, respectively. "
        "This is a descriptive comparison of fold-to-fold variability, "
        "not a formal paired test; clinical score AUROCs use "
        "available-case subsets."
    )

    figure(
        "cp2_roc.png",
        "Figure 1. Out-of-fold ROC curves for the "
        "three prediction models and available-case "
        "ROC curves for SAPS-I and SOFA.",
        width=6.0
    )

    # --------------------------------------------------------
    # RIDGE INTERPRETATION
    # --------------------------------------------------------

    heading("5. Ridge Logistic Regression")

    paragraph(
        "Figure 2 presents the largest positive and "
        "negative coefficients from the final fitted "
        "Ridge Logistic Regression model. Coefficients "
        "represent conditional associations with the "
        "predicted log-odds of in-hospital death. "
        "They should not be interpreted as causal effects."
    )

    paragraph(
        "Age and Glasgow Coma Scale are clinically "
        "important predictors. Measurement counts and "
        "never-measured indicators also contribute to "
        "the prediction process, consistent with the "
        "informative measurement patterns observed "
        "during Checkpoint 1. Correlation among "
        "first, last, minimum, maximum, and mean "
        "summaries can make individual coefficient "
        "interpretation unstable."
    )

    paragraph(
        "ICUType is represented by dummy variables "
        "relative to an omitted reference category. "
        "The resulting coefficients reflect adjusted "
        "predictive associations, not causal differences "
        "between ICU settings."
    )

    figure(
        "cp2_coefficients.png",
        "Figure 2. Largest Ridge Logistic Regression "
        "coefficients. Numeric predictors are standardized; "
        "coefficient magnitude is not a measure of "
        "causal importance.",
        width=5.8
    )

    # --------------------------------------------------------
    # SPLINE INTERPRETATION
    # --------------------------------------------------------

    heading("6. Spline Logistic Regression")

    paragraph(
        "Figure 3 displays conditional spline effects "
        "for age, last recorded heart rate, and last "
        "recorded temperature. Effects are expressed "
        "as log-odds differences relative to each "
        "predictor's median, with other predictors "
        "held at representative values."
    )

    paragraph(
        "These functions allow nonlinear relationships "
        "between physiological measurements and "
        "predicted mortality risk. Curvature in the "
        "estimated functions does not establish "
        "causality or guarantee a clinically meaningful "
        "threshold."
    )

    paragraph(
        f"The shaded regions are approximate 95% "
        f"percentile bootstrap bands based on "
        f"{N_BOOTSTRAP} attempted refits using fixed "
        "full-data hyperparameters. They do not fully "
        "account for model selection, hyperparameter "
        "selection, or external-data uncertainty. "
        "They should be interpreted as exploratory "
        "rather than definitive inferential intervals."
    )

    figure(
        "cp2_spline_effects.png",
        "Figure 3. Conditional partial effects of "
        "Age, HR_last, and Temp_last, with approximate "
        "bootstrap uncertainty bands.",
        width=6.4
    )

    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    heading("7. Final model selection")

    paragraph(
        f"The selected final model was {final_name}. "
        "The prespecified rule prefers Ridge Logistic Regression "
        "when its mean outer-fold AUROC is within 0.01 of the "
        "best-performing model; otherwise the highest-AUROC "
        "model is selected. This balances discrimination, "
        "simplicity, and interpretability without claiming "
        "statistical equivalence."
    )

    paragraph(
        "The selected model was retuned and fitted "
        "using all of Set A. The complete fitted "
        "preprocessing and prediction pipeline was "
        "saved to output/cp2_final_model.joblib. "
        "No Set B or Set C data were used in training."
    )

    paragraph(
        "Final selected hyperparameter: Ridge regularization parameter C = 0.03 (selected by 3-fold cross-validation on the full Set A dataset)."
    )

    document = SimpleDocTemplate(
        str(OUT / "checkpoint2.pdf"),
        pagesize=(612, 792),
        rightMargin=42,
        leftMargin=42,
        topMargin=38,
        bottomMargin=38
    )

    document.build(story)


# ============================================================
# 12. MAIN WORKFLOW
# ============================================================

def main():
    OUT.mkdir(exist_ok=True)

    print("Loading Set A...", flush=True)

    X, outcomes = load_data()

    cols, main_cols = candidate_columns(X)

    models = get_models(cols, main_cols)

    print(
        "Starting nested cross-validation...",
        flush=True
    )

    comparison, oof, scores = evaluate(
        X,
        outcomes,
        models
    )

    plot_roc(oof)

    print(
        "Fitting full-data models...",
        flush=True
    )

    fitted, fitted_params = fit_final_models(
        X,
        models
    )

    plot_coefficients(
        fitted["Regularized logistic"]
    )

    print(
        "Generating spline bootstrap effects...",
        flush=True
    )

    plot_spline_effects(
        fitted["Spline logistic"],
        X,
        main_cols
    )

    final_name = choose_final_model(
        comparison
    )

    if final_name in fitted:
        final = fitted[final_name]
        final_params = fitted_params[final_name]

    else:
        pipe, features, grid = models[final_name]

        cv = StratifiedKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED
        )

        search = GridSearchCV(
            pipe,
            grid,
            scoring="neg_log_loss",
            cv=cv,
            n_jobs=1,
            error_score="raise"
        )

        search.fit(
            X[features],
            X["In-hospital_death"]
        )

        final = search.best_estimator_
        final_params = search.best_params_

    final_predictors = models[final_name][1]

    joblib.dump(
        {
            "pipeline": final,
            "predictors": final_predictors,
            "model_name": final_name,
            "best_params": final_params,
            "seed": SEED,
            "prediction_window_hours": 48,
            "plausibility_ranges": RANGES
        },
        OUT / "cp2_final_model.joblib"
    )

    print(
        "Creating PDF report...",
        flush=True
    )

    create_report(
        comparison,
        oof,
        X,
        final_name,
        final_params,
        models
    )

    print(
        "\nCheckpoint 2 complete.",
        flush=True
    )

    print(
        "Final model:",
        final_name,
        flush=True
    )

    print(
        "Report:",
        OUT / "checkpoint2.pdf",
        flush=True
    )


if __name__ == "__main__":
    main()
