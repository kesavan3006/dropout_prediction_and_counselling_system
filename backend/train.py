"""Phase 1 entry point: preprocess -> train MLP + baselines -> metrics + figures.

Run from the project root:   python -m backend.train
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from backend import config as C
from backend.data_pipeline import PreparedData, prepare_data
from backend.explain import ShapEngine
from backend.mlp import DropoutMLP, predict_proba, save_mlp

MODEL_ORDER = ["MLP (Ours)", "Logistic Regression", "Random Forest", "XGBoost"]
PALETTE = {"MLP (Ours)": "#4f46e5", "Logistic Regression": "#64748b",
           "Random Forest": "#059669", "XGBoost": "#d97706"}


# ---------------------------------------------------------------- MLP -------
def train_mlp(data: PreparedData, device: str = "cpu", verbose: bool = True):
    C.set_global_seed()
    model = DropoutMLP(data.X_fit_bal.shape[1]).to(device)
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=C.MLP_LR, weight_decay=C.MLP_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    gen = torch.Generator().manual_seed(C.SEED)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(data.X_fit_bal), torch.from_numpy(data.y_fit_bal)),
        batch_size=C.MLP_BATCH_SIZE, shuffle=True, generator=gen)
    Xv = torch.from_numpy(data.X_val).to(device)
    yv = torch.from_numpy(data.y_val.astype(np.float32)).to(device)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0

    for epoch in range(1, C.MLP_MAX_EPOCHS + 1):
        model.train()
        tot_loss = tot_correct = n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            prob = model(xb)
            loss = loss_fn(prob, yb)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(xb)
            tot_correct += ((prob >= 0.5).float() == yb).sum().item()
            n += len(xb)
        model.eval()
        with torch.no_grad():
            pv = model(Xv)
            val_loss = loss_fn(pv, yv).item()
            val_acc = ((pv >= 0.5).float() == yv).float().mean().item()
        scheduler.step(val_loss)

        history["train_loss"].append(tot_loss / n)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tot_correct / n)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if val_loss < best_loss - 1e-5:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d} | train_loss {history['train_loss'][-1]:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")
        if stale >= C.MLP_PATIENCE:
            if verbose:
                print(f"  early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    model.eval()
    history["best_epoch"] = best_epoch
    history["epochs_run"] = len(history["train_loss"])
    return model.cpu(), history


# ------------------------------------------------------------ baselines ----
def train_baselines(data: PreparedData) -> dict:
    C.set_global_seed()
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=C.SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=C.SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, eval_metric="logloss",
                                 random_state=C.SEED, n_jobs=-1),
    }
    for model in models.values():
        model.fit(data.X_fit_bal, data.y_fit_bal)
    return models


# -------------------------------------------------------------- metrics ----
def compute_metrics(y_true, prob, threshold: float = C.DECISION_THRESHOLD) -> dict:
    pred = (prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, prob)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),  # [[TN, FP], [FN, TP]]
        "roc_curve": {"fpr": fpr[keep].round(5).tolist(), "tpr": tpr[keep].round(5).tolist()},
    }


# -------------------------------------------------------------- figures ----
def _style():
    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Sans")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "axes.titleweight": "bold"})


def fig_roc(metrics: dict, out: Path):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for name in MODEL_ORDER:
        m = metrics[name]
        ax.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], lw=3 if name.startswith("MLP") else 2,
                color=PALETTE[name], label=f"{name} (AUC = {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.5, label="Chance")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves: Dropout vs Graduate (held-out test set)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=13, frameon=True)
    fig.tight_layout(); fig.savefig(out / "roc_curves.png"); plt.close(fig)


def fig_confusion(metrics: dict, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, name in zip(axes.ravel(), MODEL_ORDER):
        cm = np.array(metrics[name]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 20},
                    xticklabels=["Graduate", "Dropout"], yticklabels=["Graduate", "Dropout"])
        ax.set(title=f"{name}\nacc {metrics[name]['accuracy']:.3f}", xlabel="Predicted", ylabel="Actual")
    fig.suptitle("Confusion Matrices (held-out test set)", fontsize=22, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png"); plt.close(fig)


def fig_comparison(metrics: dict, out: Path):
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x, w = np.arange(len(keys)), 0.2
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, name in enumerate(MODEL_ORDER):
        vals = [metrics[name][k] for k in keys]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=PALETTE[name])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=10)
    ax.set(xticks=x, xticklabels=labels, ylim=(0.6, 1.0), ylabel="Score",
           title="Model Comparison on the Held-out Test Set")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.tight_layout(); fig.savefig(out / "model_comparison.png"); plt.close(fig)


def fig_training(history: dict, out: Path):
    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].plot(ep, history["train_loss"], color="#4f46e5", lw=2.5, label="Train (SMOTE-balanced)")
    axes[0].plot(ep, history["val_loss"], color="#dc2626", lw=2.5, label="Validation")
    axes[0].axvline(history["best_epoch"], ls="--", color="#64748b", label=f"Best epoch ({history['best_epoch']})")
    axes[0].set(xlabel="Epoch", ylabel="BCE loss", title="MLP Loss Curves"); axes[0].legend()
    axes[1].plot(ep, history["train_acc"], color="#4f46e5", lw=2.5, label="Train")
    axes[1].plot(ep, history["val_acc"], color="#dc2626", lw=2.5, label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="MLP Accuracy Curves"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out / "mlp_training_curves.png"); plt.close(fig)


def fig_class_balance(summary: dict, out: Path):
    b, a = summary["fit_class_counts_before_smote"], summary["fit_class_counts_after_smote"]
    fig, ax = plt.subplots(figsize=(8, 6))
    x, w = np.arange(2), 0.35
    ax.bar(x - w / 2, [b["graduate"], b["dropout"]], w, label="Before SMOTE", color="#94a3b8")
    ax.bar(x + w / 2, [a["graduate"], a["dropout"]], w, label="After SMOTE", color="#4f46e5")
    ax.set(xticks=x, xticklabels=["Graduate (0)", "Dropout (1)"], ylabel="Training samples",
           title="Class Balance of the Training Split")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "class_balance_smote.png"); plt.close(fig)


# ----------------------------------------------------------------- main ----
def main(dataset: str | Path = C.DEFAULT_DATASET) -> dict:
    t0 = time.time()
    C.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _style()

    print("[1/5] Preprocessing ...")
    data = prepare_data(dataset)
    s = data.summary
    print(f"  records={s['total_records']}  labeled={s['labeled_records']}  active(Enrolled)={s['active_enrolled_records']}")
    print(f"  features: {s['n_original_features']} original -> {s['n_transformed_features']} transformed")
    print(f"  train/test = {s['train_size']}/{s['test_size']} | SMOTE fit set "
          f"{s['fit_class_counts_before_smote']} -> {s['fit_class_counts_after_smote']}")

    np.save(C.ARTIFACTS_DIR / "shap_background.npy", ShapEngine.make_background(data.X_fit))   # reused by SHAP at inference

    print("[2/5] Training MLP ...")
    mlp, history = train_mlp(data)
    save_mlp(mlp, C.ARTIFACTS_DIR / "mlp_model.pt")
    (C.ARTIFACTS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("[3/5] Training baselines ...")
    baselines = train_baselines(data)
    joblib.dump(baselines, C.ARTIFACTS_DIR / "baseline_models.joblib")

    print("[4/5] Evaluating on the held-out test set ...")
    probs = {"MLP (Ours)": predict_proba(mlp, data.X_test)}
    for name, model in baselines.items():
        probs[name] = model.predict_proba(data.X_test)[:, 1]
    metrics = {name: compute_metrics(data.y_test, probs[name]) for name in MODEL_ORDER}
    payload = {
        "threshold": C.DECISION_THRESHOLD, "seed": C.SEED, "test_size": int(len(data.y_test)),
        "positive_class": "Dropout (1)", "confusion_matrix_layout": "[[TN, FP], [FN, TP]]",
        "models": metrics, "data_summary": s,
        "mlp_training": {"best_epoch": history["best_epoch"], "epochs_run": history["epochs_run"]},
    }
    (C.ARTIFACTS_DIR / "metrics_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("[5/5] Generating figures ...")
    fig_roc(metrics, C.FIGURES_DIR); fig_confusion(metrics, C.FIGURES_DIR)
    fig_comparison(metrics, C.FIGURES_DIR); fig_training(history, C.FIGURES_DIR)
    fig_class_balance(s, C.FIGURES_DIR)

    print("\n  Model                 Acc    Prec   Rec    F1     AUC")
    for name in MODEL_ORDER:
        m = metrics[name]
        print(f"  {name:<20}  {m['accuracy']:.4f} {m['precision']:.4f} {m['recall']:.4f} {m['f1']:.4f} {m['roc_auc']:.4f}")
    print(f"\nDone in {time.time() - t0:.1f}s. Artifacts -> {C.ARTIFACTS_DIR}")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train MLP + baselines on the UCI dropout dataset")
    ap.add_argument("--dataset", default=str(C.DEFAULT_DATASET))
    main(ap.parse_args().dataset)
