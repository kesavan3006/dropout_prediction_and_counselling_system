"""Leakage, schema and model-output checks for the Phase 1 pipeline."""
import numpy as np
import pandas as pd
import pytest

from backend import config as C
from backend.data_pipeline import (clean_columns, detect_delimiter, load_preprocessor,
                                   prepare_data, read_dataset, transform_frame)
from backend.mlp import load_mlp, predict_proba


@pytest.fixture(scope="module")
def data():
    return prepare_data(C.DEFAULT_DATASET, save=False)


def test_split_sizes_and_no_overlap(data):
    assert len(data.raw_train) + len(data.raw_test) == data.summary["labeled_records"] == 3630
    assert set(data.raw_train.student_id).isdisjoint(set(data.raw_test.student_id))
    assert len(data.raw_active) == 794 and (data.raw_active.Target == "Enrolled").all()


def test_split_is_stratified(data):
    assert abs(data.y_train_full.mean() - data.y_test.mean()) < 0.01


def test_smote_applied_to_training_fit_only(data):
    assert data.y_fit_bal.mean() == pytest.approx(0.5)
    assert len(data.y_fit_bal) > len(data.y_fit)
    assert len(data.X_test) == len(data.raw_test) and len(data.X_val) == len(data.y_val)
    assert data.y_test.mean() < 0.45 and data.y_val.mean() < 0.45        # test / val stay un-balanced


def test_scaler_fitted_on_training_split_only(data):
    scaler = data.preprocessor.named_transformers_["num"].named_steps["scale"]
    train_mean = data.raw_train[C.NUMERIC_FEATURES].mean().to_numpy()
    assert np.allclose(scaler.mean_, train_mean, atol=1e-6)
    all_mean = data.raw_all_labeled[C.NUMERIC_FEATURES].mean().to_numpy()
    assert not np.allclose(scaler.mean_, all_mean, atol=1e-9)


def test_numeric_columns_are_z_scored_on_train(data):
    idx = [data.feature_names.index(f) for f in C.NUMERIC_FEATURES]
    scaled = data.preprocessor.transform(data.raw_train[C.ALL_FEATURES])[:, idx]
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(scaled.std(axis=0), 1, atol=1e-5)


def test_every_transformed_column_maps_to_an_original_feature(data):
    assert set(data.groups.values()) <= set(C.ALL_FEATURES)
    assert len(data.groups) == len(data.feature_names)


def test_header_cleaning_handles_bom_and_tab():
    cols = clean_columns(["\ufeffMarital status", "Daytime/evening attendance\t", "Nationality"])
    assert cols == ["Marital status", "Daytime/evening attendance", "Nacionality"]


def test_delimiter_detection_semicolon_and_comma(tmp_path):
    df = read_dataset(C.DEFAULT_DATASET)
    comma = tmp_path / "kaggle_style.csv"
    df.to_csv(comma, index=False, sep=",")
    assert detect_delimiter(C.DEFAULT_DATASET) == ";"
    assert detect_delimiter(comma) == ","
    pd.testing.assert_frame_equal(read_dataset(comma)[C.ALL_FEATURES], df[C.ALL_FEATURES], check_dtype=False)


def test_missing_values_are_imputed_at_inference(data):
    row = data.raw_test.iloc[[0]][C.ALL_FEATURES].copy()
    row.iloc[0, 0] = np.nan
    row["Debtor"] = np.nan
    out = transform_frame(data.preprocessor, row)
    assert not np.isnan(out).any()


def test_saved_artifacts_reproduce_the_same_transform(data):
    pre = load_preprocessor()
    a = pre.transform(data.raw_test[C.ALL_FEATURES])
    assert np.allclose(a, data.X_test, atol=1e-5)


def test_mlp_outputs_valid_probabilities(data):
    model = load_mlp(C.ARTIFACTS_DIR / "mlp_model.pt")
    p = predict_proba(model, data.X_test)
    assert p.shape == (len(data.X_test),) and p.min() >= 0 and p.max() <= 1
    assert ((p >= 0.5).astype(int) == data.y_test).mean() > 0.85
