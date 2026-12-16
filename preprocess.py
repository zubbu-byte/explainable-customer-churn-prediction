from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
PASSTHROUGH_COLS = ["SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLS = NUMERIC_COLS + PASSTHROUGH_COLS + CATEGORICAL_COLS


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Clean raw Telco DataFrame and return features X and binary target y."""
    work = df.copy()
    work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce").fillna(0.0)
    work["SeniorCitizen"] = pd.to_numeric(work["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    work["tenure"] = pd.to_numeric(work["tenure"], errors="raise").astype(float)
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="raise").astype(float)

    if work["Churn"].dtype == object:
        y_series = work["Churn"].astype(str).str.strip().map({"Yes": 1, "No": 0})
    else:
        y_series = work["Churn"]
    if y_series.isna().any():
        raise ValueError("Unexpected values in Churn column; expected Yes/No.")

    X = work[FEATURE_COLS].copy()
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype(str).str.strip()
    return X, y_series.to_numpy(dtype=np.int64)


def build_preprocessor() -> ColumnTransformer:
    """Create unfitted ColumnTransformer for numeric, passthrough, and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("pass", "passthrough", PASSTHROUGH_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_schema(X: pd.DataFrame) -> dict:
    """Extract allowed categorical values and numeric ranges for validation and UI."""
    categorical = {
        col: sorted(X[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_COLS
    }
    numeric = {
        col: {
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "median": float(X[col].median()),
        }
        for col in NUMERIC_COLS
    }
    return {
        "categorical": categorical,
        "numeric": numeric,
        "senior_citizen": [0, 1],
        "feature_order": FEATURE_COLS,
    }


def split_and_preprocess(
    df: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS_DIR,
    random_state: int = 42,
    save: bool = True,
) -> dict:
    """Clean, stratify-split 70/15/15, fit preprocessor on train only, and save artifacts."""
    X, y = clean_dataframe(df)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_t = preprocessor.transform(X_val).astype(np.float32)
    X_test_t = preprocessor.transform(X_test).astype(np.float32)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    schema = build_schema(X)

    n_clusters = min(50, len(X_train_t))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    kmeans.fit(X_train_t)
    background = kmeans.cluster_centers_.astype(np.float32)

    if save:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
        (artifacts_dir / "feature_names.json").write_text(
            json.dumps(feature_names, indent=2)
        )
        (artifacts_dir / "schema.json").write_text(json.dumps(schema, indent=2))
        np.save(artifacts_dir / "background.npy", background)
        np.save(artifacts_dir / "X_train.npy", X_train_t)

    return {
        "X_train": X_train_t,
        "y_train": y_train,
        "X_val": X_val_t,
        "y_val": y_val,
        "X_test": X_test_t,
        "y_test": y_test,
        "X_train_raw": X_train,
        "X_val_raw": X_val,
        "X_test_raw": X_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "schema": schema,
        "background": background,
    }
