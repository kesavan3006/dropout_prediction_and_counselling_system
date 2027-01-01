"""SHAP explainability bridge for the MLP.

Uses shap.GradientExplainer (expected gradients) on the transformed 111-column
space and then sums the SHAP values of every one-hot column back onto its
ORIGINAL feature. SHAP is additive, so the aggregated values are exact sums and
all explanations are expressed in the 36 human-readable dataset features.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

from backend import config as C
from backend.mlp import DropoutMLP, load_mlp, predict_proba

warnings.filterwarnings("ignore", category=UserWarning, module="shap")

N_BACKGROUND = 100
N_SAMPLES = 2000
SHAP_RSEED = C.SEED


class _ColumnOutput(nn.Module):
    """GradientExplainer wants a (n, k) output; the MLP returns (n,)."""

    def __init__(self, model: DropoutMLP):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).unsqueeze(-1)


class ShapEngine:
    def __init__(self, model: DropoutMLP, background: np.ndarray,
                 feature_names: list[str], groups: dict[str, str]):
        self.model = model.eval()
        self.background = np.asarray(background, dtype=np.float32)
        self.feature_names = feature_names
        self.original_features = list(C.ALL_FEATURES)
        # membership matrix: transformed column -> original feature
        index = {f: i for i, f in enumerate(self.original_features)}
        G = np.zeros((len(feature_names), len(self.original_features)), dtype=np.float64)
        for j, name in enumerate(feature_names):
            G[j, index[groups[name]]] = 1.0
        self._G = G
        self.base_value = float(predict_proba(self.model, self.background).mean())
        self._explainer = shap.GradientExplainer(_ColumnOutput(self.model).eval(),
                                                 torch.from_numpy(self.background))

    # ---------------------------------------------------------------- core --
    def explain(self, X: np.ndarray, chunk: int = 1) -> dict:
        """Return per-ORIGINAL-feature SHAP values (probability units).

        chunk=1 re-seeds before every student, so a student's explanation is identical whether
        explained alone, in an upload, or in the batch evaluation (no batch-position noise).
        """
        X = np.ascontiguousarray(X, dtype=np.float32)
        parts = []
        for start in range(0, len(X), chunk):
            C.set_global_seed()
            sv = self._explainer.shap_values(torch.from_numpy(X[start:start + chunk]),
                                             nsamples=N_SAMPLES, rseed=SHAP_RSEED)
            parts.append(np.asarray(sv).reshape(len(X[start:start + chunk]), -1))
        full = np.vstack(parts)
        pred = predict_proba(self.model, X)
        return {
            "shap": full @ self._G,                         # (n, 36)
            "base_value": self.base_value,
            "prediction": pred,
            "additivity_error": np.abs(full.sum(1) + self.base_value - pred),
        }

    def explain_frame(self, X: np.ndarray, raw: pd.DataFrame) -> list[dict]:
        out = self.explain(X)
        rows = []
        for i in range(len(X)):
            rows.append({
                "probability": float(out["prediction"][i]),
                "base_value": out["base_value"],
                "shap": {f: float(out["shap"][i, k]) for k, f in enumerate(self.original_features)},
                "values": {f: float(raw.iloc[i][f]) for f in self.original_features},
            })
        return rows

    # ------------------------------------------------------------ builders --
    @classmethod
    def from_artifacts(cls, artifacts: Path = C.ARTIFACTS_DIR) -> "ShapEngine":
        schema = json.loads((artifacts / "feature_names.json").read_text(encoding="utf-8"))
        background = np.load(artifacts / "shap_background.npy")
        return cls(load_mlp(artifacts / "mlp_model.pt"), background,
                   schema["feature_names"], schema["groups"])

    @staticmethod
    def make_background(X_fit: np.ndarray, n: int = N_BACKGROUND) -> np.ndarray:
        rng = np.random.RandomState(C.SEED)
        return X_fit[rng.choice(len(X_fit), size=min(n, len(X_fit)), replace=False)].astype(np.float32)


def global_importance(shap_orig: np.ndarray, features: list[str] | None = None) -> list[dict]:
    """Mean |SHAP| per original feature, sorted descending."""
    features = features or list(C.ALL_FEATURES)
    mean_abs = np.abs(shap_orig).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [{"feature": features[i], "mean_abs_shap": float(mean_abs[i])} for i in order]
