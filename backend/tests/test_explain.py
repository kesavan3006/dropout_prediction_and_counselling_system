"""SHAP explanations must not depend on batch composition or order."""
import numpy as np
import pytest

from backend import config as C
from backend.data_pipeline import prepare_data
from backend.explain import ShapEngine


@pytest.fixture(scope="module")
def setup():
    return prepare_data(C.DEFAULT_DATASET, save=False), ShapEngine.from_artifacts()


def test_shap_identical_alone_and_in_batch(setup):
    data, eng = setup
    batch = eng.explain(data.X_test[:20])["shap"]
    for i in (0, 7, 19):
        assert np.allclose(eng.explain(data.X_test[i:i + 1])["shap"][0], batch[i], atol=1e-12)


def test_shap_is_order_independent_and_handles_reversed_views(setup):
    data, eng = setup
    fwd = eng.explain(data.X_test[:15])["shap"]
    rev = eng.explain(data.X_test[:15][::-1])["shap"][::-1]
    assert np.allclose(fwd, rev, atol=1e-12)


def test_shap_aggregates_to_36_original_features_and_is_nearly_additive(setup):
    data, eng = setup
    out = eng.explain(data.X_test[:30])
    assert out["shap"].shape == (30, 36)
    assert out["additivity_error"].mean() < 0.03
