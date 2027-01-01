# DL-Based Dropout Prediction and Counseling System

An explainable, prescriptive student retention framework combining a **PyTorch Multi-Layer Perceptron (MLP)**, **deterministic per-student SHAP (`GradientExplainer`)**, and **A* heuristic search** over a structured counseling action space, served via a **FastAPI** backend with role-based access control.

Built on the UCI **Predict Students' Dropout and Academic Success** dataset (Dataset ID 697; 4,424 student records, 36 features) to move higher-education early-warning systems beyond static `if/else` decision maps (such as ADPoCS) toward optimal, explainable intervention planning.

---

## Key Results & Benchmarks

| Component | Metric | Verified Result |
| :--- | :--- | :--- |
| **Predictive Core (PyTorch MLP)** | Test Accuracy | **93.0%** |
| **Predictive Core (PyTorch MLP)** | F1-Score | **0.911** |
| **Predictive Core (PyTorch MLP)** | ROC-AUC | **0.975** |
| **Prescriptive Planner (A* vs. Static Rules)** | Overall Staff Effort Reduction | **40.3%** |
| **Prescriptive Planner (A* vs. Static Rules)** | Like-for-Like Staff Effort Reduction | **44.5%** |
| **Constraint Compliance** | Financial-Before-Academic Ordering | **100%** |
| **Automated Verification** | `pytest` Unit & Integration Suite | **78 / 78 passing** |

---

## Architecture Overview

1. **Leakage-Free Data Pipeline (`backend/data_pipeline.py`)**
   - Splits the 3,630 terminal records (`Graduate`: 2,209; `Dropout`: 1,421) into stratified train/test sets while holding out the 794 currently `Enrolled` students as the live early-warning cohort.
   - Applies feature scaling and **train-only SMOTE** to handle class imbalance without data leakage.
2. **Deep Learning Classifier (`backend/mlp.py`, `backend/train.py`)**
   - PyTorch MLP trained for binary dropout risk estimation and benchmarked against Logistic Regression, Random Forest, and XGBoost.
   - Scores active students into calibrated **Low**, **Medium**, and **High** risk tiers.
3. **Deterministic Explainability (`backend/explain.py`, `backend/risk_driver_extractor.py`)**
   - Uses per-student seeded SHAP `GradientExplainer` to eliminate batch-order variance and map feature attributions into actionable risk domains.
4. **Prescriptive A* Counseling Planner (`backend/a_star_planner.py`, `backend/counseling_protocols.json`)**
   - Searches over discrete counseling interventions minimizing staff effort cost $g(n)$ guided by an admissible heuristic $h(n)$.
   - Enforces domain constraints such as resolving financial/tuition holds before academic interventions, and benchmarks directly against an ADPoCS-style static baseline (`backend/static_baseline.py`).
5. **REST API Backend (`backend/api.py`, `backend/service.py`)**
   - FastAPI service with JWT role-based authentication (`admin` / `advisor`), Pydantic validation, batch CSV upload, live custom student prediction, protocol cost management, and interactive Swagger UI at `/docs`.

---

## Visual Highlights

| Model Benchmark | A* vs. Static Counseling Cost |
| :---: | :---: |
| ![Model Comparison](reports/figures/model_comparison.png) | ![A* vs Static Cost](reports/figures/astar_vs_static_cost.png) |

Additional evaluation plots (ROC curves, confusion matrices, MLP training curves, SMOTE balance, global SHAP attributions, and an example A* pathway) are available in [`reports/figures/`](reports/figures/).

---

## Project Structure

```text
.
├── backend/
│   ├── api.py                      # FastAPI routes, JWT auth, Swagger schemas
│   ├── service.py                  # Inference, SHAP, and A* orchestration layer
│   ├── config.py                   # Paths, thresholds, and runtime settings
│   ├── data_pipeline.py            # Preprocessing, encoding, train-only SMOTE
│   ├── mlp.py                      # PyTorch MLP architecture
│   ├── train.py                    # Training & 4-model benchmark runner
│   ├── explain.py                  # Deterministic SHAP GradientExplainer
│   ├── risk_driver_extractor.py    # Maps SHAP attributions to risk drivers
│   ├── a_star_planner.py           # A* heuristic counseling pathway search
│   ├── static_baseline.py          # ADPoCS-style static rule baseline
│   ├── evaluate_prescriptive.py    # Prescriptive evaluation & sensitivity sweeps
│   ├── counseling_protocols.json   # Intervention actions, effort costs & rules
│   ├── artifacts/                  # Saved models, scalers, SHAP arrays & metrics
│   ├── data/dataset.csv            # UCI Student Dropout dataset (#697)
│   └── tests/                      # 78 automated unit & integration tests
├── reports/figures/                # Publication-ready evaluation charts
├── requirements.txt                # Python dependencies
├── run_backend.bat                 # Windows quick-start launcher
└── .gitignore
