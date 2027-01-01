"""Data loading, cleaning, encoding, scaling, splitting and SMOTE balancing.

Leakage rules enforced here
---------------------------
1. The 80/20 stratified split happens BEFORE anything is fitted.
2. The ColumnTransformer (imputer / scaler / one-hot) is fitted on the training
   split only.
3. A validation split is carved out of the training split BEFORE SMOTE.
4. SMOTE touches the training-fit portion only: never validation, never test.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend import config as C


# ---------------------------------------------------------------- loading ---
def _delimiter_from_header(header: str) -> str:
    counts = {d: header.count(d) for d in (";", ",", "|")}
    best = max(counts, key=counts.get)
    if counts[best] >= 5:
        return best
    try:
        return csv.Sniffer().sniff(header, delimiters=";,\t|").delimiter
    except csv.Error:
        return ","


def read_dataset_bytes(raw: bytes, require_target: bool = False) -> pd.DataFrame:
    """Parse an uploaded CSV (delimiter auto-detected, BOM / tab headers cleaned)."""
    text = raw.decode("utf-8-sig", errors="replace")
    header = text.split("\n", 1)[0]
    df = pd.read_csv(io.StringIO(text), sep=_delimiter_from_header(header))
    df.columns = clean_columns(list(df.columns))
    return normalise_frame(df, require_target=require_target)


def detect_delimiter(path: str | Path) -> str:
    """Pick the delimiter by counting candidates on the header line.

    The raw UCI file uses ';' and the Kaggle mirror uses ','. The header also
    contains a stray TAB inside 'Daytime/evening attendance', so TAB is only a
    last-resort candidate and csv.Sniffer is not trusted on its own.
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        header = fh.readline()
    counts = {d: header.count(d) for d in (";", ",", "|")}
    best = max(counts, key=counts.get)
    if counts[best] >= 5:
        return best
    try:
        return csv.Sniffer().sniff(header, delimiters=";,\t|").delimiter
    except csv.Error:
        return ","


def clean_columns(columns: list[str]) -> list[str]:
    cleaned = []
    for col in columns:
        col = col.replace("\ufeff", "").strip()
        col = re.sub(r"\s+", " ", col)
        cleaned.append(C.COLUMN_ALIASES.get(col, col))
    return cleaned


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read the CSV with automatic delimiter detection and header cleaning."""
    delimiter = detect_delimiter(path)
    df = pd.read_csv(path, sep=delimiter, encoding="utf-8-sig")
    df.columns = clean_columns(list(df.columns))
    return normalise_frame(df)


def normalise_frame(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Trim whitespace, coerce numerics and validate the expected schema."""
    df = df.copy()
    df.columns = clean_columns(list(df.columns))
    missing = [c for c in C.ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if require_target:
        if C.TARGET_COL not in df.columns:
            raise ValueError(f"Dataset has no '{C.TARGET_COL}' column")
        df[C.TARGET_COL] = df[C.TARGET_COL].astype(str).str.strip().str.title()
    for col in C.ALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ----------------------------------------------------------- preprocessor ---
def build_preprocessor() -> ColumnTransformer:
    """Reusable ColumnTransformer shared by training, SHAP and live inference."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),                      # Z-score
    ])
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=C.RARE_CATEGORY_MIN_FREQ,
            sparse_output=False,
        )),
    ])
    return ColumnTransformer(
        [("num", numeric, C.NUMERIC_FEATURES),
         ("bin", binary, C.BINARY_FEATURES),
         ("cat", nominal, C.NOMINAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def feature_group_map(feature_names: list[str]) -> dict[str, str]:
    """Map each transformed column back to its ORIGINAL dataset feature.

    SHAP values are additive, so summing the values of all one-hot columns of a
    feature gives that feature's exact contribution. This keeps explanations
    expressed in the 36 human-readable original features.
    """
    originals = sorted(C.ALL_FEATURES, key=len, reverse=True)
    mapping = {}
    for name in feature_names:
        if name in C.ALL_FEATURES:
            mapping[name] = name
            continue
        owner = next((o for o in originals if name.startswith(o + "_")), None)
        if owner is None:
            raise ValueError(f"Cannot map transformed column '{name}' to an original feature")
        mapping[name] = owner
    return mapping


# ------------------------------------------------------------------- data ---
@dataclass
class PreparedData:
    preprocessor: ColumnTransformer
    feature_names: list[str]
    groups: dict[str, str]
    # model-ready arrays
    X_fit_bal: np.ndarray       # SMOTE-balanced training-fit set
    y_fit_bal: np.ndarray
    X_fit: np.ndarray           # un-balanced training-fit set (SHAP background)
    y_fit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_train_full: np.ndarray    # whole 80 % training split (un-balanced)
    y_train_full: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    # raw frames (original features + student_id) for dashboards / inference
    raw_train: pd.DataFrame
    raw_test: pd.DataFrame
    raw_active: pd.DataFrame
    raw_all_labeled: pd.DataFrame
    summary: dict = field(default_factory=dict)


def prepare_data(csv_path: str | Path, artifacts_dir: str | Path = C.ARTIFACTS_DIR,
                 save: bool = True) -> PreparedData:
    C.set_global_seed()
    df = read_dataset(csv_path)
    df.insert(0, "student_id", np.arange(len(df)))

    active = df[df[C.TARGET_COL] == C.ENROLLED_LABEL].reset_index(drop=True)
    labeled = df[df[C.TARGET_COL].isin([C.DROPOUT_LABEL, C.GRADUATE_LABEL])].reset_index(drop=True)
    y_all = (labeled[C.TARGET_COL] == C.DROPOUT_LABEL).astype(int).to_numpy()

    # 1) split BEFORE balancing or fitting anything
    idx_train, idx_test = train_test_split(
        np.arange(len(labeled)), test_size=C.TEST_SIZE, stratify=y_all, random_state=C.SEED)
    raw_train, raw_test = labeled.iloc[idx_train], labeled.iloc[idx_test]
    y_train, y_test = y_all[idx_train], y_all[idx_test]

    # 2) fit the preprocessor on the training split only
    pre = build_preprocessor().fit(raw_train[C.ALL_FEATURES])
    names = list(pre.get_feature_names_out())
    groups = feature_group_map(names)
    X_train = pre.transform(raw_train[C.ALL_FEATURES]).astype(np.float32)
    X_test = pre.transform(raw_test[C.ALL_FEATURES]).astype(np.float32)

    # 3) validation split carved from the training split BEFORE SMOTE
    i_fit, i_val = train_test_split(
        np.arange(len(X_train)), test_size=C.VAL_SIZE, stratify=y_train, random_state=C.SEED)
    X_fit, y_fit = X_train[i_fit], y_train[i_fit]
    X_val, y_val = X_train[i_val], y_train[i_val]

    # 4) SMOTE on the training-fit portion only
    smote = SMOTE(random_state=C.SEED, k_neighbors=C.SMOTE_K_NEIGHBORS)
    X_bal, y_bal = smote.fit_resample(X_fit, y_fit)

    summary = {
        "total_records": int(len(df)),
        "labeled_records": int(len(labeled)),
        "active_enrolled_records": int(len(active)),
        "raw_class_counts": {k: int(v) for k, v in df[C.TARGET_COL].value_counts().items()},
        "n_original_features": len(C.ALL_FEATURES),
        "n_transformed_features": len(names),
        "train_size": int(len(raw_train)), "test_size": int(len(raw_test)),
        "fit_size": int(len(X_fit)), "val_size": int(len(X_val)),
        "train_dropout_rate": float(y_train.mean()), "test_dropout_rate": float(y_test.mean()),
        "fit_class_counts_before_smote": {"graduate": int((y_fit == 0).sum()), "dropout": int((y_fit == 1).sum())},
        "fit_class_counts_after_smote": {"graduate": int((y_bal == 0).sum()), "dropout": int((y_bal == 1).sum())},
        "delimiter": detect_delimiter(csv_path),
    }

    data = PreparedData(
        preprocessor=pre, feature_names=names, groups=groups,
        X_fit_bal=X_bal.astype(np.float32), y_fit_bal=y_bal.astype(np.float32),
        X_fit=X_fit, y_fit=y_fit, X_val=X_val, y_val=y_val,
        X_train_full=X_train, y_train_full=y_train, X_test=X_test, y_test=y_test,
        raw_train=raw_train.reset_index(drop=True), raw_test=raw_test.reset_index(drop=True),
        raw_active=active, raw_all_labeled=labeled, summary=summary,
    )
    if save:
        save_artifacts(data, Path(artifacts_dir))
    return data


def save_artifacts(data: PreparedData, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(data.preprocessor, out / "preprocessor.joblib")
    schema = {
        "feature_names": data.feature_names,
        "groups": data.groups,
        "original_features": C.ALL_FEATURES,
        "numeric_features": C.NUMERIC_FEATURES,
        "binary_features": C.BINARY_FEATURES,
        "nominal_features": C.NOMINAL_FEATURES,
    }
    (out / "feature_names.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (out / "data_summary.json").write_text(json.dumps(data.summary, indent=2), encoding="utf-8")
    data.raw_active.to_csv(out / "active_students.csv", index=False)
    data.raw_train.to_csv(out / "train_raw.csv", index=False)
    data.raw_test.to_csv(out / "test_raw.csv", index=False)
    # fitted scaler parameters in a human-readable form (documented in README)
    scaler = data.preprocessor.named_transformers_["num"].named_steps["scale"]
    (out / "scaler_params.json").write_text(json.dumps({
        "features": C.NUMERIC_FEATURES,
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
    }, indent=2), encoding="utf-8")


def load_preprocessor(artifacts_dir: str | Path = C.ARTIFACTS_DIR) -> ColumnTransformer:
    return joblib.load(Path(artifacts_dir) / "preprocessor.joblib")


def transform_frame(pre: ColumnTransformer, frame: pd.DataFrame) -> np.ndarray:
    """Live-inference transformation: identical to training."""
    frame = normalise_frame(frame, require_target=False)
    return pre.transform(frame[C.ALL_FEATURES]).astype(np.float32)
