"""FastAPI backend: auth, overview, students, profiles, uploads and the protocol configurator.

Run from the project root:   uvicorn backend.api:app --reload --port 8000
Interactive docs:            http://localhost:8000/docs
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import jwt
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend import config as C
from backend.data_pipeline import read_dataset_bytes
from backend.service import MAX_UPLOAD_ROWS, Service

JWT_SECRET = os.environ.get("ADVISOR_JWT_SECRET", "demo-secret-change-me-in-production")
JWT_ALGORITHM = "HS256"
TOKEN_TTL_SECONDS = 8 * 3600


def _hash(password: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), b"retention-demo-salt", 60_000).hex()


# Demo accounts (pre-filled on the login screen for presentations).
USERS = {
    "admin": {"hash": _hash("admin123"), "role": "admin", "name": "Dr. A. Kumar (Admin)"},
    "advisor": {"hash": _hash("advisor123"), "role": "advisor", "name": "Ms. R. Priya (Advisor)"},
}

state: dict[str, Service] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["svc"] = Service()
    yield
    state.clear()


app = FastAPI(title="Prescriptive Student Retention API", version="1.0.0", lifespan=lifespan,
              description="MLP dropout prediction + SHAP explanations + A* counseling pathways.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
if C.FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=C.FIGURES_DIR), name="figures")

bearer = HTTPBearer(auto_error=False)


def svc() -> Service:
    return state["svc"]


# ------------------------------------------------------------------- auth ---
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class User(BaseModel):
    username: str
    role: Literal["admin", "advisor"]
    name: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: User


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> User:
    if creds is None:
        raise HTTPException(401, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})
    try:
        data = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Session expired, please sign in again")
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid token")
    return User(username=data["sub"], role=data["role"], name=data["name"])


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "Administrator role required")
    return user


@app.post("/api/auth/login", response_model=TokenResponse, tags=["auth"])
def login(body: LoginRequest):
    user = USERS.get(body.username)
    if not user or not hmac.compare_digest(user["hash"], _hash(body.password)):
        raise HTTPException(401, "Incorrect username or password")
    now = int(time.time())
    token = jwt.encode({"sub": body.username, "role": user["role"], "name": user["name"],
                        "iat": now, "exp": now + TOKEN_TTL_SECONDS}, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return TokenResponse(access_token=token, expires_in=TOKEN_TTL_SECONDS,
                         user=User(username=body.username, role=user["role"], name=user["name"]))


@app.get("/api/auth/me", response_model=User, tags=["auth"])
def me(user: User = Depends(current_user)):
    return user


@app.get("/api/health", tags=["meta"])
def health():
    return {"status": "ok", "model_loaded": "svc" in state, "seed": C.SEED}


# ------------------------------------------------------------- validation ---
BOUNDS = {
    "Application order": (0, 20), "Previous qualification (grade)": (0, 200), "Admission grade": (0, 200),
    "Age at enrollment": (14, 100), "Unemployment rate": (0, 40), "Inflation rate": (-10, 30), "GDP": (-20, 20),
}
for sem in ("1st", "2nd"):
    for unit in ("credited", "enrolled", "evaluations", "approved", "without evaluations"):
        BOUNDS[f"Curricular units {sem} sem ({unit})"] = (0, 60)
    BOUNDS[f"Curricular units {sem} sem (grade)"] = (0, 20)
for f in C.NOMINAL_FEATURES:
    BOUNDS[f] = (0, 9999)      # nominal codes, e.g. Course goes up to 9991


def validate_feature_values(values: dict) -> dict:
    errors = []
    unknown = [k for k in values if k not in C.ALL_FEATURES]
    if unknown:
        errors.append(f"Unknown feature(s): {unknown}")
    for k, v in values.items():
        if k not in C.ALL_FEATURES or v is None:
            continue
        if k in C.BINARY_FEATURES and v not in (0, 1):
            errors.append(f"'{k}' must be 0 or 1 (got {v})")
        elif k in BOUNDS and not BOUNDS[k][0] <= v <= BOUNDS[k][1]:
            errors.append(f"'{k}' must be between {BOUNDS[k][0]} and {BOUNDS[k][1]} (got {v})")
    if errors:
        raise ValueError("; ".join(errors))
    return values


class StudentInput(BaseModel):
    """Any subset of the 36 dataset features; missing ones are imputed with training-set defaults."""
    model_config = ConfigDict(extra="forbid")
    values: dict[str, float | None]

    @field_validator("values")
    @classmethod
    def _check(cls, v):
        if not v:
            raise ValueError("Provide at least one feature value")
        return validate_feature_values(v)


class ProtocolOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    costs: dict[str, float] = Field(default_factory=dict)
    settings: dict[str, float] = Field(default_factory=dict)

    @field_validator("costs")
    @classmethod
    def _costs(cls, v):
        for k, g in v.items():
            if not 0 <= g <= 100:
                raise ValueError(f"Cost for '{k}' must be between 0 and 100")
        return v

    @field_validator("settings")
    @classmethod
    def _settings(cls, v):
        allowed = {"target_residual_points", "high_risk_probability", "medium_risk_probability"}
        bad = set(v) - allowed
        if bad:
            raise ValueError(f"Settings not editable: {sorted(bad)}; allowed: {sorted(allowed)}")
        if "target_residual_points" in v and not 1 <= v["target_residual_points"] <= 50:
            raise ValueError("target_residual_points must be between 1 and 50")
        for k in ("high_risk_probability", "medium_risk_probability"):
            if k in v and not 0 < v[k] < 1:
                raise ValueError(f"{k} must be between 0 and 1")
        return v


class SimulateRequest(ProtocolOverrides):
    student_id: int | None = Field(default=None, ge=0)
    flags: dict[str, float] | None = None

    @model_validator(mode="after")
    def _flags(self):
        if self.flags:
            from backend.risk_driver_extractor import ALL_FLAGS
            bad = set(self.flags) - set(ALL_FLAGS)
            if bad:
                raise ValueError(f"Unknown flags: {sorted(bad)}")
            if any(s < 0 or s > 200 for s in self.flags.values()):
                raise ValueError("Flag severities must be between 0 and 200")
        return self


def _check_overrides(s: Service, body: ProtocolOverrides):
    unknown = set(body.costs) - set(s.protocols.actions)
    if unknown:
        raise HTTPException(422, f"Unknown action ids: {sorted(unknown)}")
    merged = {**s.settings, **body.settings}
    if merged["medium_risk_probability"] >= merged["high_risk_probability"]:
        raise HTTPException(422, "medium_risk_probability must be lower than high_risk_probability")


# ----------------------------------------------------------------- routes ---
FEATURE_GROUPS = {
    "demographic": ["Marital status", "Nacionality", "Gender", "Age at enrollment", "International",
                    "Displaced", "Educational special needs"],
    "application": ["Application mode", "Application order", "Course", "Daytime/evening attendance",
                    "Previous qualification", "Previous qualification (grade)", "Admission grade"],
    "socio-economic": ["Mother's qualification", "Father's qualification", "Mother's occupation",
                       "Father's occupation", "Debtor", "Tuition fees up to date", "Scholarship holder"],
    "academic": [f"Curricular units {sem} sem ({u})" for sem in ("1st", "2nd")
                 for u in ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")],
    "macro-economic": ["Unemployment rate", "Inflation rate", "GDP"],
}


@app.get("/api/schema", tags=["students"])
def feature_schema(_: User = Depends(current_user)):
    """Feature metadata used by the 'Add Custom Student' form (type, bounds, default, valid codes)."""
    s = svc()
    cats = {}
    onehot = s.pre.named_transformers_["cat"].named_steps["onehot"]
    for name, values in zip(C.NOMINAL_FEATURES, onehot.categories_):
        cats[name] = [int(v) for v in values]
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    feats = []
    for f in C.ALL_FEATURES:
        kind = "binary" if f in C.BINARY_FEATURES else "nominal" if f in C.NOMINAL_FEATURES else "numeric"
        lo, hi = (0, 1) if kind == "binary" else BOUNDS[f]
        feats.append({"name": f, "kind": kind, "group": group_of[f], "min": lo, "max": hi,
                      "default": s.defaults[f], "codes": cats.get(f)})
    return {"features": feats, "groups": list(FEATURE_GROUPS)}


@app.get("/api/overview", tags=["dashboard"])
def overview(_: User = Depends(current_user)):
    return svc().overview()


@app.get("/api/students", tags=["students"])
def students(q: str = "", tier: Literal["", "High", "Medium", "Low"] = "",
             split: Literal["", "train", "test", "active"] = "", actual: Literal["", "Dropout", "Graduate", "Enrolled"] = "",
             sort: Literal["probability", "student_id", "astar_cost", "age", "sem2_approved"] = "probability",
             order: Literal["asc", "desc"] = "desc", page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200),
             _: User = Depends(current_user)):
    return svc().list_students(q, tier, split, actual, sort, order, page, page_size)


@app.get("/api/students/{student_id}", tags=["students"])
def student_profile(student_id: int, include_alternatives: bool = True, _: User = Depends(current_user)):
    res = svc().student_profile(student_id, include_alternatives)
    if res is None:
        raise HTTPException(404, f"Student {student_id} not found")
    return res


@app.post("/api/predict", tags=["students"])
def predict_custom(body: StudentInput, _: User = Depends(current_user)):
    """'Add Custom Student' simulator: full prescriptive profile for hand-entered values."""
    s = svc()
    values, imputed = s.fill_defaults(body.values)
    return s.profile(values, None, {"split": "custom", "actual": None}, imputed=imputed)


@app.post("/api/upload", tags=["students"])
async def upload_csv(file: UploadFile = File(...), _: User = Depends(current_user)):
    if not (file.filename or "").lower().endswith((".csv", ".txt")):
        raise HTTPException(422, "Please upload a .csv file")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        df = read_dataset_bytes(raw, require_target=False)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception:
        raise HTTPException(422, "Could not parse the CSV file")
    if df.empty:
        raise HTTPException(422, "The CSV file has no rows")
    if len(df) > MAX_UPLOAD_ROWS:
        raise HTTPException(413, f"Too many rows ({len(df)}); the limit is {MAX_UPLOAD_ROWS}")
    bad = []
    for f in C.ALL_FEATURES:
        col = df[f].dropna()
        if f in C.BINARY_FEATURES and not col.isin([0, 1]).all():
            bad.append(f"'{f}' must contain only 0/1")
        elif f in BOUNDS and ((col < BOUNDS[f][0]) | (col > BOUNDS[f][1])).any():
            bad.append(f"'{f}' has values outside {BOUNDS[f][0]}..{BOUNDS[f][1]}")
    if bad:
        raise HTTPException(422, "Invalid values: " + "; ".join(bad[:6]))
    return {"filename": file.filename, **svc().batch(df)}


@app.get("/api/protocols", tags=["protocols"])
def get_protocols(_: User = Depends(current_user)):
    s = svc()
    return {"current": s.protocols.to_dict(), "defaults": s.default_protocols.to_dict()}


@app.post("/api/protocols/simulate", tags=["protocols"])
def simulate(body: SimulateRequest, _: User = Depends(current_user)):
    """Sandbox: re-run A* with edited costs / thresholds without changing the live configuration."""
    s = svc()
    _check_overrides(s, body)
    try:
        return s.simulate(body.costs, body.settings, body.student_id, body.flags)
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]))


@app.put("/api/protocols", tags=["protocols"])
def apply_protocols(body: ProtocolOverrides, _: User = Depends(require_admin)):
    """Admin only: make the edited costs / thresholds the live configuration."""
    s = svc()
    _check_overrides(s, body)
    return {"current": s.apply_protocols(body.costs, body.settings).to_dict()}


@app.post("/api/protocols/reset", tags=["protocols"])
def reset_protocols(_: User = Depends(require_admin)):
    return {"current": svc().reset_protocols().to_dict()}


@app.get("/api/figures", tags=["meta"])
def list_figures(_: User = Depends(current_user)):
    return {"figures": sorted(p.name for p in C.FIGURES_DIR.glob("*.png"))}
