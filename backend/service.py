"""Business logic behind the API: scoring, explanation, flags, A* planning, batch + what-if."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from backend import config as C
from backend.a_star_planner import Protocols, plan
from backend.data_pipeline import load_preprocessor, read_dataset, transform_frame
from backend.explain import ShapEngine
from backend.mlp import predict_proba
from backend.risk_driver_extractor import POINTS_PER_PROBABILITY, extract_risk_flags, unmapped_risk
from backend.static_baseline import static_plan

FIN_ACTIONS = {"financial_review", "hardship_grant", "dean_escalation"}
ACAD_ACTIONS = {"academic_advisor", "peer_tutoring"}
MAX_UPLOAD_ROWS = 1500
MAX_EXPLAINED_PER_UPLOAD = 300
LIST_COLUMNS = {
    "Age at enrollment": "age", "Tuition fees up to date": "tuition_up_to_date", "Debtor": "debtor",
    "Scholarship holder": "scholarship", "Displaced": "displaced",
    "Curricular units 1st sem (approved)": "sem1_approved", "Curricular units 2nd sem (approved)": "sem2_approved",
    "Curricular units 2nd sem (grade)": "sem2_grade", "Course": "course",
}


def _read_json(name: str, default=None):
    path = C.ARTIFACTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


class Service:
    def __init__(self, artifacts: Path = C.ARTIFACTS_DIR, dataset: Path = C.DEFAULT_DATASET):
        self.lock = threading.RLock()
        self.default_protocols = Protocols.from_json()
        self.protocols = Protocols.from_json()
        self.pre = load_preprocessor(artifacts)
        self.engine = ShapEngine.from_artifacts(artifacts)
        self.metrics = _read_json("metrics_summary.json")
        self.shap_global = _read_json("shap_global.json")
        self.presc = _read_json("prescriptive_summary.json")
        self.stored = _read_json("prescriptive_results.json", [])
        self.stored_by_id = {r["student_id"]: r for r in self.stored}

        df = read_dataset(dataset)
        df.insert(0, "student_id", np.arange(len(df)))
        self.raw = df.set_index("student_id", drop=False)
        train = pd.read_csv(artifacts / "train_raw.csv")
        self.defaults = {f: float(train[f].mode().iloc[0]) if f in C.BINARY_FEATURES + C.NOMINAL_FEATURES
                         else float(train[f].median()) for f in C.ALL_FEATURES}

        scores = pd.read_csv(artifacts / "student_scores.csv").set_index("student_id")
        table = scores.join(self.raw[list(LIST_COLUMNS)].rename(columns=LIST_COLUMNS))
        table["n_flags"] = [len(self.stored_by_id[i]["flags"]) if i in self.stored_by_id else None for i in table.index]
        table["astar_cost"] = [self.stored_by_id[i]["astar_cost"] if i in self.stored_by_id else None for i in table.index]
        self.table = table.reset_index()

    # ------------------------------------------------------------ helpers ---
    @property
    def settings(self) -> dict:
        return self.protocols.settings

    def tier_of(self, p: float, settings: dict | None = None) -> str:
        s = settings or self.settings
        return "High" if p >= s["high_risk_probability"] else "Medium" if p >= s["medium_risk_probability"] else "Low"

    def fill_defaults(self, values: dict) -> tuple[dict, list[str]]:
        full, imputed = {}, []
        for f in C.ALL_FEATURES:
            v = values.get(f)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                full[f] = self.defaults[f]
                imputed.append(f)
            else:
                full[f] = float(v)
        return full, imputed

    def explain(self, X: np.ndarray) -> dict:
        with self.lock:
            return self.engine.explain(X)

    # ------------------------------------------------------------ profile ---
    def profile(self, values: dict, student_id: int | None = None, meta: dict | None = None,
                protocols: Protocols | None = None, imputed: list[str] | None = None) -> dict:
        protocols = protocols or self.protocols
        X = transform_frame(self.pre, pd.DataFrame([values]))
        out = self.explain(X)
        prob = float(out["prediction"][0])
        shap_d = {f: float(out["shap"][0, j]) for j, f in enumerate(C.ALL_FEATURES)}
        tier = self.tier_of(prob, protocols.settings)
        flags = extract_risk_flags(values, shap_d, protocols.settings["flag_min_severity"])
        flag_dict = {f.flag: f.severity for f in flags}

        contributions = sorted(({"feature": f, "value": values[f], "shap": round(shap_d[f] * POINTS_PER_PROBABILITY, 3)}
                                for f in C.ALL_FEATURES), key=lambda c: -abs(c["shap"]))
        top = contributions[:15]
        result = {
            "student_id": student_id, "probability": prob, "tier": tier, **(meta or {}),
            "values": values, "imputed_fields": imputed or [],
            "shap": {"base_value": out["base_value"] * 100, "prediction": prob * 100, "unit": "risk points (percentage points of dropout probability)",
                     "top": top, "other_features_total": round(sum(c["shap"] for c in contributions[15:]), 3),
                     "additivity_error": float(out["additivity_error"][0] * 100)},
            "flags": [f.to_dict() for f in flags],
            "unmapped_risk_points": round(unmapped_risk(shap_d, flags), 3),
            "protocol_settings": protocols.settings,
        }
        if tier == "Low":
            result.update(plan=None, static=None, comparison=None,
                          note="Low risk: no counseling pathway is generated. Flags (if any) are informational.")
        else:
            pl, st = plan(flag_dict, protocols), static_plan(flag_dict, protocols)
            result.update(plan=pl, static=st, comparison=self.compare(pl, st), note="")
        return result

    @staticmethod
    def compare(pl: dict, st: dict) -> dict:
        a, s = pl["total_cost"], st["total_cost"]
        ids = [x["action_id"] for x in pl["steps"]]
        fin = [i for i, x in enumerate(ids) if x in FIN_ACTIONS]
        ac = [i for i, x in enumerate(ids) if x in ACAD_ACTIONS]
        if fin and ac and min(fin) < min(ac):
            note = ("A* clears the financial hold first, so academic support then runs at full effectiveness. "
                    "The static list has no order, so tutoring may start while the tuition hold is still open.")
        elif ac and not fin:
            note = "No financial hold needs action for this student, so A* goes straight to the cheapest academic support."
        else:
            note = "A* orders the actions by cost-effectiveness; the static rules emit an unordered list."
        return {"astar_cost": a, "static_cost": s, "cost_saved": round(s - a, 3),
                "pct_saved": round((s - a) / s * 100, 1) if s else 0.0,
                "static_goal_reached": st["goal_reached"], "static_effective_cost": st["effective_cost"],
                "static_residual": st["residual"], "astar_steps": len(pl["steps"]),
                "static_actions": len(st["actions"]), "ordering_advantage": note}

    def student_profile(self, student_id: int, include_alternatives: bool = True) -> dict | None:
        if student_id not in self.raw.index:
            return None
        row = self.raw.loc[student_id]
        values = {f: float(row[f]) for f in C.ALL_FEATURES}
        meta = self.table[self.table.student_id == student_id].iloc[0]
        res = self.profile(values, student_id, {"split": meta["split"], "actual": meta["actual"]})
        if not include_alternatives and res.get("plan"):
            res["plan"]["alternatives"] = []
        return res

    # --------------------------------------------------------------- list ---
    def list_students(self, q: str = "", tier: str = "", split: str = "", actual: str = "",
                      sort: str = "probability", order: str = "desc", page: int = 1, page_size: int = 25) -> dict:
        t = self.table.copy()
        s = self.settings
        t["tier"] = np.select([t.probability >= s["high_risk_probability"], t.probability >= s["medium_risk_probability"]],
                              ["High", "Medium"], default="Low")
        if q:
            t = t[t.student_id.astype(str).str.contains(q.strip(), regex=False)]
        if split:
            t = t[t.split == split]
        if actual:
            t = t[t.actual == actual]
        counts = t.tier.value_counts().to_dict()
        if tier:
            t = t[t.tier == tier]
        t = t.sort_values([sort, "student_id"], ascending=[order == "asc", True], na_position="last")
        total = len(t)
        page_df = t.iloc[(page - 1) * page_size: page * page_size]
        items = page_df.replace({np.nan: None}).to_dict(orient="records")
        for it in items:
            it["probability"] = round(float(it["probability"]), 4)
        return {"total": total, "page": page, "page_size": page_size,
                "tier_counts": {k: int(counts.get(k, 0)) for k in ("High", "Medium", "Low")}, "items": items}

    # ----------------------------------------------------------- overview ---
    def overview(self) -> dict:
        s = self.settings
        probs = self.table.probability
        active = self.table[self.table.split == "active"]
        test = self.table[self.table.split == "test"]
        mlp = self.metrics["models"]["MLP (Ours)"]
        pt = (self.presc or {}).get("test_set", {})
        models = [{"model": name, **{k: v for k, v in m.items() if k not in ("confusion_matrix", "roc_curve")},
                   "confusion_matrix": m["confusion_matrix"], "roc_curve": m["roc_curve"]}
                  for name, m in self.metrics["models"].items()]
        return {
            "kpis": {
                "total_students": int(len(self.table)), "active_students": int(len(active)),
                "high_risk_active": int((active.probability >= s["high_risk_probability"]).sum()),
                "high_risk_test": int((test.probability >= s["high_risk_probability"]).sum()),
                "high_risk_all": int((probs >= s["high_risk_probability"]).sum()),
                "mlp_accuracy": mlp["accuracy"], "mlp_auc": mlp["roc_auc"], "mlp_f1": mlp["f1"],
                "avg_cost_saved": pt.get("mean_cost_saved"), "pct_cost_saved": pt.get("pct_cost_saved"),
                "like_for_like_pct_saved": pt.get("like_for_like", {}).get("pct_cost_saved"),
            },
            "models": models,
            "global_shap": (self.shap_global or {}).get("importance", [])[:15],
            "prescriptive": {"test_set": pt, "active_pool": (self.presc or {}).get("active_pool"),
                             "sensitivity": (self.presc or {}).get("sensitivity")},
            "tier_counts_active": {"High": int((active.probability >= s["high_risk_probability"]).sum()),
                                   "Medium": int(((active.probability >= s["medium_risk_probability"]) & (active.probability < s["high_risk_probability"])).sum()),
                                   "Low": int((active.probability < s["medium_risk_probability"]).sum())},
            "data_summary": self.metrics.get("data_summary"), "settings": s,
        }

    # -------------------------------------------------------------- batch ---
    def batch(self, df: pd.DataFrame) -> dict:
        n = len(df)
        rows_full, imputed_counts = [], 0
        for _, r in df.iterrows():
            full, imp = self.fill_defaults({f: r[f] for f in C.ALL_FEATURES})
            rows_full.append(full)
            imputed_counts += len(imp)
        frame = pd.DataFrame(rows_full)
        X = transform_frame(self.pre, frame)
        probs = predict_proba(self.engine.model, X)
        ids = df["student_id"].astype(int).tolist() if "student_id" in df.columns else list(range(1, n + 1))
        actual = df["Target"].tolist() if "Target" in df.columns else [None] * n
        tiers = [self.tier_of(float(p)) for p in probs]

        to_explain = [i for i in np.argsort(-probs) if tiers[i] == "High"][:MAX_EXPLAINED_PER_UPLOAD]
        explained = {}
        if to_explain:
            out = self.explain(X[to_explain])
            for k, i in enumerate(to_explain):
                shap_d = {f: float(out["shap"][k, j]) for j, f in enumerate(C.ALL_FEATURES)}
                flags = extract_risk_flags(rows_full[i], shap_d, self.protocols.settings["flag_min_severity"])
                fd = {f.flag: f.severity for f in flags}
                pl, st = plan(fd, self.protocols, with_alternatives=False), static_plan(fd, self.protocols)
                top = max(shap_d, key=shap_d.get)
                explained[int(i)] = {"flags": [f.flag for f in flags], "astar_cost": pl["total_cost"], "static_cost": st["total_cost"],
                                     "static_goal_reached": st["goal_reached"], "top_driver": top, "steps": [s["short_name"] for s in pl["steps"]]}
        rows = []
        for i in range(n):
            e = explained.get(i)
            rows.append({"row": i + 1, "student_id": ids[i], "actual": actual[i], "probability": round(float(probs[i]), 4),
                         "tier": tiers[i], "explained": e is not None, "n_flags": len(e["flags"]) if e else None,
                         "flags": e["flags"] if e else [], "astar_cost": e["astar_cost"] if e else None,
                         "static_cost": e["static_cost"] if e else None, "static_goal_reached": e["static_goal_reached"] if e else None,
                         "top_driver": e["top_driver"] if e else None,
                         "steps": e["steps"] if e else [], "values": rows_full[i]})
        rows.sort(key=lambda r: -r["probability"])
        ex = [r for r in rows if r["explained"] and r["astar_cost"] is not None]
        saved = sum(r["static_cost"] - r["astar_cost"] for r in ex)
        static_total = sum(r["static_cost"] for r in ex)
        like = [r for r in ex if r["static_goal_reached"]]
        like_static = sum(r["static_cost"] for r in like)
        not_explained = sum(1 for t in tiers if t == "High") - len(ex)
        return {"n_rows": n, "tier_counts": {t: tiers.count(t) for t in ("High", "Medium", "Low")},
                "n_explained": len(ex), "high_risk_not_explained": max(not_explained, 0),
                "mean_cost_astar": float(np.mean([r["astar_cost"] for r in ex])) if ex else None,
                "mean_cost_static": float(np.mean([r["static_cost"] for r in ex])) if ex else None,
                "pct_cost_saved": round(saved / static_total * 100, 1) if static_total else None,
                "pct_cost_saved_like_for_like": round(sum(r["static_cost"] - r["astar_cost"] for r in like) / like_static * 100, 1) if like_static else None,
                "static_goal_reached_pct": round(len(like) / len(ex) * 100, 1) if ex else None,
                "cost_note": "Static plans that never reach the target residual risk can look cheaper; the like-for-like figure compares only students for whom the static plan also reaches it.",
                "imputed_cells": imputed_counts, "rows": rows}

    # ------------------------------------------------------- configurator ---
    def simulate(self, costs: dict, settings: dict, student_id: int | None, flags: dict | None) -> dict:
        override = self.protocols.with_overrides(costs=costs, settings=settings)
        out = {"settings": override.settings, "actions": [{"id": a.id, "g": a.g} for a in override.actions.values()]}
        flag_dict = None
        if student_id is not None:
            prof = self.student_profile(student_id, include_alternatives=False)
            if prof is None:
                raise KeyError(f"Unknown student {student_id}")
            flag_dict = {f["flag"]: f["severity"] for f in prof["flags"]}
            out["student"] = {"student_id": student_id, "probability": prof["probability"], "flags": flag_dict}
        elif flags:
            flag_dict = flags
        if flag_dict is not None:
            out["current_plan"] = plan(flag_dict, self.protocols)
            out["new_plan"] = plan(flag_dict, override)
            out["new_static"] = static_plan(flag_dict, override)
        # population what-if on the stored high-risk test students
        pop = [r for r in self.stored if r["split"] == "test" and r["probability"] >= override.settings["high_risk_probability"]
               and r["flags"]]
        cur, new, stat, dean, usage = [], [], [], 0, {}
        for r in pop:
            a, b = plan(r["flags"], self.protocols, with_alternatives=False), plan(r["flags"], override, with_alternatives=False)
            sp = static_plan(r["flags"], override)
            cur.append(a["total_cost"]); new.append(b["total_cost"]); stat.append(sp["total_cost"])
            for step in b["steps"]:
                usage[step["action_id"]] = usage.get(step["action_id"], 0) + 1
        n = max(len(pop), 1)
        out["population"] = {
            "n_students": len(pop), "mean_cost_current": float(np.mean(cur)) if cur else 0.0,
            "mean_cost_new": float(np.mean(new)) if new else 0.0, "mean_cost_static": float(np.mean(stat)) if stat else 0.0,
            "pct_change_vs_current": round((np.mean(new) - np.mean(cur)) / np.mean(cur) * 100, 1) if cur and np.mean(cur) else 0.0,
            "pct_saved_vs_static": round((np.sum(stat) - np.sum(new)) / np.sum(stat) * 100, 1) if stat and np.sum(stat) else 0.0,
            "action_usage_pct": {k: round(v / n * 100, 1) for k, v in sorted(usage.items())},
            "note": "Computed on the stored high-risk test-set students (flags fixed at the default extraction threshold).",
        }
        return out

    def apply_protocols(self, costs: dict, settings: dict) -> Protocols:
        with self.lock:
            self.protocols = self.protocols.with_overrides(costs=costs, settings=settings)
            return self.protocols

    def reset_protocols(self) -> Protocols:
        with self.lock:
            self.protocols = Protocols.from_json()
            return self.protocols
