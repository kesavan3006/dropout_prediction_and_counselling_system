"""End-to-end API tests using FastAPI's TestClient (real model, real artifacts)."""
import io
import time

import jwt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import config as C
from backend.api import JWT_ALGORITHM, JWT_SECRET, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c
        tok = c.post("/api/auth/login", json={"username": "admin", "password": "admin123"}).json()["access_token"]
        c.post("/api/protocols/reset", headers={"Authorization": f"Bearer {tok}"})


def login(client, user="admin", pw="admin123"):
    r = client.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="module")
def admin(client):
    return login(client)


@pytest.fixture(scope="module")
def advisor(client):
    return login(client, "advisor", "advisor123")


# ------------------------------------------------------------------- auth ---
def test_login_success_returns_token_and_user(client):
    r = client.post("/api/auth/login", json={"username": "advisor", "password": "advisor123"})
    body = r.json()
    assert r.status_code == 200 and body["token_type"] == "bearer" and body["user"]["role"] == "advisor"


@pytest.mark.parametrize("payload", [{"username": "admin", "password": "wrong"},
                                     {"username": "nobody", "password": "admin123"}])
def test_login_rejects_bad_credentials(client, payload):
    assert client.post("/api/auth/login", json=payload).status_code == 401


def test_login_validates_payload(client):
    assert client.post("/api/auth/login", json={"username": "", "password": "x"}).status_code == 422


def test_protected_routes_require_a_token(client):
    for path in ("/api/overview", "/api/students", "/api/students/1", "/api/protocols"):
        assert client.get(path).status_code == 401
    assert client.get("/api/overview", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_expired_token_is_rejected(client):
    token = jwt.encode({"sub": "admin", "role": "admin", "name": "x", "exp": int(time.time()) - 10},
                       JWT_SECRET, algorithm=JWT_ALGORITHM)
    r = client.get("/api/overview", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401 and "expired" in r.json()["detail"].lower()


def test_health_is_public(client):
    assert client.get("/api/health").json()["status"] == "ok"


# --------------------------------------------------------------- overview ---
def test_overview_contains_kpis_models_and_shap(client, admin):
    o = client.get("/api/overview", headers=admin).json()
    assert o["kpis"]["total_students"] == 4424 and o["kpis"]["active_students"] == 794
    assert 0.85 < o["kpis"]["mlp_accuracy"] < 1 and o["kpis"]["avg_cost_saved"] > 0
    assert {m["model"] for m in o["models"]} == {"MLP (Ours)", "Logistic Regression", "Random Forest", "XGBoost"}
    assert len(o["global_shap"]) == 15 and o["global_shap"][0]["mean_abs_shap"] >= o["global_shap"][-1]["mean_abs_shap"]


# --------------------------------------------------------------- students ---
def test_student_list_is_high_risk_first_and_paginated(client, admin):
    page1 = client.get("/api/students?page_size=10", headers=admin).json()
    probs = [i["probability"] for i in page1["items"]]
    assert probs == sorted(probs, reverse=True) and page1["total"] == 4424 and len(probs) == 10
    page2 = client.get("/api/students?page_size=10&page=2", headers=admin).json()
    assert {i["student_id"] for i in page1["items"]}.isdisjoint({i["student_id"] for i in page2["items"]})


def test_student_list_filters(client, admin):
    r = client.get("/api/students?tier=High&split=active&page_size=200", headers=admin).json()
    assert r["total"] > 0 and all(i["tier"] == "High" and i["split"] == "active" for i in r["items"])
    one = client.get("/api/students?q=1744", headers=admin).json()
    assert any(i["student_id"] == 1744 for i in one["items"])
    assert client.get("/api/students?tier=Extreme", headers=admin).status_code == 422
    assert client.get("/api/students?page_size=1000", headers=admin).status_code == 422


def test_student_profile_structure(client, admin):
    p = client.get("/api/students/1744", headers=admin).json()
    assert p["tier"] == "High" and 0.9 < p["probability"] <= 1
    assert p["plan"]["steps"][0]["action_id"] == "warning_email"
    for s in p["plan"]["steps"]:
        assert {"g", "h", "f", "reasoning", "short_name"} <= set(s)
    assert p["plan"]["alternatives"] and p["static"]["ordered"] is False
    assert p["comparison"]["static_cost"] > p["comparison"]["astar_cost"]
    assert len(p["shap"]["top"]) == 15 and p["flags"]


def test_student_profile_is_deterministic(client, admin):
    a = client.get("/api/students/2000", headers=admin).json()
    b = client.get("/api/students/2000", headers=admin).json()
    assert a["probability"] == b["probability"] and a["shap"]["top"] == b["shap"]["top"]


def test_low_risk_student_gets_no_plan(client, admin):
    low = client.get("/api/students?tier=Low&page_size=1", headers=admin).json()["items"][0]["student_id"]
    p = client.get(f"/api/students/{low}", headers=admin).json()
    assert p["tier"] == "Low" and p["plan"] is None and p["note"]


def test_unknown_student_is_404(client, admin):
    assert client.get("/api/students/999999", headers=admin).status_code == 404


# ---------------------------------------------------------------- predict ---
RISKY = {"Tuition fees up to date": 0, "Debtor": 1, "Scholarship holder": 0, "Displaced": 1, "Age at enrollment": 27,
         "Curricular units 1st sem (enrolled)": 6, "Curricular units 1st sem (approved)": 1,
         "Curricular units 1st sem (grade)": 8.5, "Curricular units 2nd sem (enrolled)": 6,
         "Curricular units 2nd sem (approved)": 0, "Curricular units 2nd sem (grade)": 0}
SAFE = {"Tuition fees up to date": 1, "Debtor": 0, "Scholarship holder": 1,
        "Curricular units 1st sem (enrolled)": 6, "Curricular units 1st sem (approved)": 6,
        "Curricular units 1st sem (grade)": 15, "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 6, "Curricular units 2nd sem (grade)": 15}


def test_custom_student_high_and_low_risk(client, admin):
    hi = client.post("/api/predict", json={"values": RISKY}, headers=admin).json()
    lo = client.post("/api/predict", json={"values": SAFE}, headers=admin).json()
    assert hi["tier"] == "High" and hi["plan"]["total_cost"] > 0 and hi["split"] == "custom"
    assert lo["tier"] == "Low" and lo["probability"] < hi["probability"]
    assert len(hi["imputed_fields"]) == 36 - len(RISKY)
    ids = [s["action_id"] for s in hi["plan"]["steps"]]
    fin = [i for i, x in enumerate(ids) if x in ("financial_review", "hardship_grant")]
    ac = [i for i, x in enumerate(ids) if x in ("academic_advisor", "peer_tutoring")]
    if fin and ac:
        assert min(fin) < min(ac)


@pytest.mark.parametrize("values,fragment", [
    ({"Not a feature": 1}, "Unknown feature"),
    ({"Debtor": 2}, "must be 0 or 1"),
    ({"Age at enrollment": 5}, "between 14 and 100"),
    ({"Curricular units 1st sem (grade)": 25}, "between 0 and 20"),
    ({}, "at least one"),
])
def test_custom_student_validation(client, admin, values, fragment):
    r = client.post("/api/predict", json={"values": values}, headers=admin)
    assert r.status_code == 422 and fragment in r.text


def test_predict_rejects_extra_top_level_fields(client, admin):
    assert client.post("/api/predict", json={"values": SAFE, "hack": 1}, headers=admin).status_code == 422


# ----------------------------------------------------------------- upload ---
def csv_bytes(n=40, sep=";"):
    df = pd.read_csv(C.ARTIFACTS_DIR / "test_raw.csv").drop(columns=["student_id"]).head(n)
    return df.to_csv(index=False, sep=sep).encode()


@pytest.mark.parametrize("sep", [";", ","])
def test_csv_upload_both_delimiters(client, admin, sep):
    r = client.post("/api/upload", files={"file": ("students.csv", csv_bytes(sep=sep), "text/csv")}, headers=admin)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["n_rows"] == 40 and sum(b["tier_counts"].values()) == 40
    probs = [x["probability"] for x in b["rows"]]
    assert probs == sorted(probs, reverse=True)
    assert all(x["explained"] for x in b["rows"] if x["tier"] == "High")
    assert b["n_explained"] > 0 and b["pct_cost_saved"] is not None
    assert b["static_goal_reached_pct"] is not None and "static_goal_reached" in next(r for r in b["rows"] if r["explained"])
    if b["pct_cost_saved_like_for_like"] is not None:
        assert b["pct_cost_saved_like_for_like"] > 0          # A* is never costlier when static also meets the target


def test_upload_missing_columns_and_bad_values(client, admin):
    df = pd.read_csv(C.ARTIFACTS_DIR / "test_raw.csv").head(5)
    no_col = df.drop(columns=["Debtor"]).to_csv(index=False, sep=";").encode()
    r = client.post("/api/upload", files={"file": ("a.csv", no_col, "text/csv")}, headers=admin)
    assert r.status_code == 422 and "Debtor" in r.text
    df.loc[0, "Gender"] = 7
    r = client.post("/api/upload", files={"file": ("a.csv", df.to_csv(index=False, sep=";").encode(), "text/csv")}, headers=admin)
    assert r.status_code == 422 and "Gender" in r.text


def test_upload_rejects_non_csv_and_empty(client, admin):
    assert client.post("/api/upload", files={"file": ("a.pdf", b"x", "application/pdf")}, headers=admin).status_code == 422
    header_only = ";".join(C.ALL_FEATURES).encode()
    assert client.post("/api/upload", files={"file": ("a.csv", header_only, "text/csv")}, headers=admin).status_code == 422


def test_upload_requires_auth(client):
    assert client.post("/api/upload", files={"file": ("a.csv", csv_bytes(3), "text/csv")}).status_code == 401


# -------------------------------------------------------------- protocols ---
def test_get_protocols(client, advisor):
    p = client.get("/api/protocols", headers=advisor).json()
    assert len(p["current"]["actions"]) == 7 and p["current"]["settings"]["target_residual_points"] == 10.0


def test_simulate_changes_pathway_and_reports_population(client, advisor):
    base = client.post("/api/protocols/simulate", json={"student_id": 1744}, headers=advisor).json()
    changed = client.post("/api/protocols/simulate", json={"student_id": 1744, "costs": {"hardship_grant": 30}}, headers=advisor).json()
    assert [s["action_id"] for s in base["new_plan"]["steps"]] != [s["action_id"] for s in changed["new_plan"]["steps"]]
    assert changed["new_plan"]["total_cost"] > base["new_plan"]["total_cost"]
    assert changed["current_plan"]["total_cost"] == base["new_plan"]["total_cost"]    # live config untouched
    assert changed["population"]["n_students"] > 200 and changed["population"]["mean_cost_new"] > changed["population"]["mean_cost_current"]


def test_simulate_with_manual_flags_and_stricter_target(client, advisor):
    flags = {"FINANCIAL_TUITION": 20, "ACADEMIC_SEM2_DECLINE": 30}
    a = client.post("/api/protocols/simulate", json={"flags": flags}, headers=advisor).json()
    b = client.post("/api/protocols/simulate", json={"flags": flags, "settings": {"target_residual_points": 5}}, headers=advisor).json()
    assert b["new_plan"]["total_cost"] >= a["new_plan"]["total_cost"]


@pytest.mark.parametrize("body", [
    {"costs": {"made_up_action": 3}},
    {"costs": {"peer_tutoring": -2}},
    {"settings": {"flag_min_severity": 1}},
    {"settings": {"target_residual_points": 0}},
    {"settings": {"high_risk_probability": 0.2, "medium_risk_probability": 0.4}},
    {"flags": {"NOT_A_FLAG": 5}},
    {"student_id": -1},
])
def test_simulate_validation(client, advisor, body):
    assert client.post("/api/protocols/simulate", json=body, headers=advisor).status_code == 422


def test_simulate_unknown_student_404(client, advisor):
    assert client.post("/api/protocols/simulate", json={"student_id": 999999}, headers=advisor).status_code == 404


def test_only_admin_can_apply_protocols(client, advisor, admin):
    body = {"costs": {"peer_tutoring": 9}}
    assert client.put("/api/protocols", json=body, headers=advisor).status_code == 403
    assert client.post("/api/protocols/reset", headers=advisor).status_code == 403
    assert client.put("/api/protocols", json=body).status_code == 401


def test_admin_apply_changes_live_behaviour_and_reset_restores(client, admin):
    before = client.get("/api/students?tier=High", headers=admin).json()["total"]
    r = client.put("/api/protocols", json={"settings": {"high_risk_probability": 0.9}}, headers=admin)
    assert r.status_code == 200 and r.json()["current"]["settings"]["high_risk_probability"] == 0.9
    assert client.get("/api/students?tier=High", headers=admin).json()["total"] < before
    client.put("/api/protocols", json={"costs": {"financial_review": 20}}, headers=admin)
    p = client.get("/api/students/1744", headers=admin).json()
    assert all(s["action_id"] != "financial_review" for s in p["plan"]["steps"])
    client.post("/api/protocols/reset", headers=admin)
    assert client.get("/api/students?tier=High", headers=admin).json()["total"] == before


def test_figures_are_served(client):
    assert client.get("/figures/roc_curves.png").status_code == 200


def test_schema_describes_all_36_features(client, admin):
    s = client.get("/api/schema", headers=admin).json()
    names = [f["name"] for f in s["features"]]
    assert names == C.ALL_FEATURES and set(s["groups"]) >= {"academic", "socio-economic"}
    course = next(f for f in s["features"] if f["name"] == "Course")
    assert course["kind"] == "nominal" and 9500 in course["codes"]
    assert next(f for f in s["features"] if f["name"] == "Debtor")["kind"] == "binary"
    assert all(f["group"] for f in s["features"])
    # every default and every listed code must itself pass the API validation
    r = client.post("/api/predict", json={"values": {f["name"]: f["default"] for f in s["features"]}}, headers=admin)
    assert r.status_code == 200


def test_upload_results_match_single_student_profiles(client, admin):
    """A student must get the same prescription whether scored in an upload or opened individually."""
    df = pd.read_csv(C.ARTIFACTS_DIR / "test_raw.csv").head(40)          # keeps the student_id column
    r = client.post("/api/upload", files={"file": ("t.csv", df.to_csv(index=False, sep=";").encode(), "text/csv")}, headers=admin)
    rows = [x for x in r.json()["rows"] if x["explained"]]
    assert len(rows) >= 5
    for row in rows:
        prof = client.get(f"/api/students/{row['student_id']}", headers=admin).json()
        assert prof["probability"] == pytest.approx(row["probability"], abs=1e-4)
        assert prof["plan"]["total_cost"] == row["astar_cost"]
        assert prof["static"]["total_cost"] == row["static_cost"]
        assert [f["flag"] for f in prof["flags"]] == row["flags"]


def test_list_cost_column_matches_profile_cost(client, admin):
    items = client.get("/api/students?tier=High&split=test&page_size=15", headers=admin).json()["items"]
    checked = 0
    for it in items:
        if it["astar_cost"] is not None:
            assert client.get(f"/api/students/{it['student_id']}", headers=admin).json()["plan"]["total_cost"] == it["astar_cost"]
            checked += 1
    assert checked >= 10
