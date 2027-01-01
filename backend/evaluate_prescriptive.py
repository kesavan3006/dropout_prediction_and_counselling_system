"""Phase 2 entry point: SHAP -> risk flags -> A* vs static rules over real students.

Run from the project root:   python -m backend.evaluate_prescriptive
Outputs: artifacts/{shap_global,prescriptive_summary,prescriptive_results,student_scores}.*
         reports/figures/{shap_summary,shap_global_bar,astar_vs_static_cost,astar_example_pathway}.png
"""
from __future__ import annotations

import json
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.patches import FancyBboxPatch

from backend import config as C
from backend.a_star_planner import Protocols, plan
from backend.data_pipeline import prepare_data, transform_frame
from backend.explain import ShapEngine, global_importance
from backend.mlp import predict_proba
from backend.risk_driver_extractor import extract_risk_flags, unmapped_risk
from backend.static_baseline import static_plan

FIN_ACTIONS = {"financial_review", "hardship_grant", "dean_escalation"}
ACAD_ACTIONS = {"academic_advisor", "peer_tutoring"}


def tier(p: float, settings: dict) -> str:
    if p >= settings["high_risk_probability"]:
        return "High"
    return "Medium" if p >= settings["medium_risk_probability"] else "Low"


def student_record(row: pd.Series, shap_row: np.ndarray, prob: float, protocols: Protocols) -> dict:
    values = {f: float(row[f]) for f in C.ALL_FEATURES}
    shap_d = {f: float(shap_row[j]) for j, f in enumerate(C.ALL_FEATURES)}
    flags = extract_risk_flags(values, shap_d, protocols.settings["flag_min_severity"])
    fd = {f.flag: f.severity for f in flags}
    return {"flags": fd, "unmapped": unmapped_risk(shap_d, flags), "plan": plan(fd, protocols, with_alternatives=False),
            "static": static_plan(fd, protocols)}


def summarise(records: list[dict]) -> dict:
    rows = [r for r in records if r["flags"] and r["plan"]["steps"]]
    if not rows:
        return {"n_students": len(records)}
    a = np.array([r["plan"]["total_cost"] for r in rows])
    s = np.array([r["static"]["total_cost"] for r in rows])
    se = np.array([r["static"]["effective_cost"] for r in rows])
    ok = np.array([r["static"]["goal_reached"] for r in rows])
    # Ordering check: applicable when the tuition flag is STILL open after the mandatory e-mail
    # and an academic intervention is needed. Correct order = no academic step runs while it is open.
    both, order_ok, academic_steps, penalised_steps = [], 0, 0, 0
    for r in rows:
        steps, target = r["plan"]["steps"], r["plan"]["target_residual_points"]
        acad = [x for x in steps if x["action_id"] in ACAD_ACTIONS]
        if acad and steps[0]["remaining_after"].get("FINANCIAL_TUITION", 0) > target:
            both.append(r)
            bad = [x for x in acad if x["penalty"] is not None]
            order_ok += int(not bad)
        academic_steps += len(acad)
        penalised_steps += sum(x["penalty"] is not None for x in acad)
    like = ok
    return {
        "n_students": len(records), "n_needing_intervention": len(rows),
        "astar_mean_cost": float(a.mean()), "static_mean_cost": float(s.mean()),
        "mean_cost_saved": float((s - a).mean()),
        "pct_cost_saved": float((s - a).sum() / s.sum() * 100),
        "pct_students_astar_cheaper": float((a < s).mean() * 100),
        "pct_students_equal": float((a == s).mean() * 100),
        "pct_students_astar_costlier": float((a > s).mean() * 100),
        "static_goal_reached_pct": float(ok.mean() * 100),
        "astar_goal_reached_pct": float(np.mean([r["plan"]["goal_reached"] for r in rows]) * 100),
        "like_for_like": {  # only students for whom the static plan also reaches the target
            "n_students": int(like.sum()), "astar_mean_cost": float(a[like].mean()),
            "static_mean_cost": float(s[like].mean()), "mean_cost_saved": float((s[like] - a[like]).mean()),
            "pct_cost_saved": float((s[like] - a[like]).sum() / s[like].sum() * 100),
            "astar_never_costlier": bool((a[like] <= se[like] + 1e-9).all()),
        },
        "static_effective_mean_cost": float(se.mean()),
        "static_penalties_mean": float(np.mean([r["static"].get("penalties_incurred", 0) for r in rows])),
        "mean_steps": float(np.mean([len(r["plan"]["steps"]) for r in rows])),
        "dean_escalation_pct": float(np.mean([any(x["action_id"] == "dean_escalation" for x in r["plan"]["steps"]) for r in rows]) * 100),
        "mean_runtime_ms": float(np.mean([r["plan"]["stats"]["runtime_ms"] for r in rows])),
        "mean_nodes_expanded": float(np.mean([r["plan"]["stats"]["expanded"] for r in rows])),
        "financial_before_academic": {"n_applicable": len(both), "pct_correct_order": float(order_ok / len(both) * 100) if both else None,
                                      "academic_steps_total": academic_steps, "academic_steps_run_while_tuition_open": penalised_steps},
        "mean_flags_per_student": float(np.mean([len(r["flags"]) for r in rows])),
        "mean_unmapped_risk_points": float(np.mean([r["unmapped"] for r in rows])),
    }


# ------------------------------------------------------------------ figures --
def fig_shap_summary(shap_test, raw_test, out):
    plt.figure(figsize=(11, 8))
    shap.summary_plot(shap_test, raw_test[C.ALL_FEATURES], feature_names=C.ALL_FEATURES,
                      max_display=15, show=False, plot_size=None)
    plt.title("SHAP Summary: Drivers of Predicted Dropout Risk (MLP, test set)", fontweight="bold", fontsize=15)
    plt.xlabel("SHAP value (impact on dropout probability)")
    plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight"); plt.close()


def fig_shap_bar(importance, out):
    top = importance[:15][::-1]
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh([t["feature"] for t in top], [t["mean_abs_shap"] for t in top], color="#4f46e5")
    for i, t in enumerate(top):
        ax.text(t["mean_abs_shap"] + 0.0015, i, f"{t['mean_abs_shap']:.3f}", va="center", fontsize=10)
    ax.set(xlabel="Mean |SHAP value| (probability units)", title="Global Feature Importance (MLP + SHAP)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "shap_global_bar.png"); plt.close(fig)


def fig_cost(summary, sweep, per_student, out):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    ax = axes[0]
    like = summary["like_for_like"]
    names = ["All high-risk\nstudents", "Like-for-like\n(static reaches goal)"]
    x, w = np.arange(2), 0.35
    ax.bar(x - w / 2, [summary["static_mean_cost"], like["static_mean_cost"]], w, color="#dc2626", label="Static if/else (ADPoCS-style)")
    ax.bar(x + w / 2, [summary["astar_mean_cost"], like["astar_mean_cost"]], w, color="#4f46e5", label="A* prescriptive")
    for i, (sv, av) in enumerate([(summary["static_mean_cost"], summary["astar_mean_cost"]), (like["static_mean_cost"], like["astar_mean_cost"])]):
        ax.text(i - w / 2, sv + 0.2, f"{sv:.1f}", ha="center"); ax.text(i + w / 2, av + 0.2, f"{av:.1f}", ha="center")
    ax.set(xticks=x, xticklabels=names, ylabel="Mean staff cost g per student", title="Average Staff Cost",
           ylim=(0, summary["static_mean_cost"] * 1.35))
    ax.legend(loc="upper center", fontsize=11, ncol=1); ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.hist(per_student, bins=range(int(min(per_student)) - 1, int(max(per_student)) + 3), color="#4f46e5", edgecolor="white")
    ax.axvline(0, color="#dc2626", ls="--", lw=2)
    ax.set(xlabel="Static cost minus A* cost (per student)", ylabel="Students",
           title="Per-student Cost Saved")
    ax.text(0.02, 0.97, "left of 0: static was cheaper\nbut left risk unresolved", transform=ax.transAxes, va="top", fontsize=11, color="#64748b")
    ax = axes[2]
    ax.plot(sweep["target"], sweep["static"], "o-", color="#dc2626", lw=2.5, label="Static (nominal)")
    ax.plot(sweep["target"], sweep["astar"], "o-", color="#4f46e5", lw=2.5, label="A*")
    for tx, sy, pct in zip(sweep["target"], sweep["static"], sweep["static_goal_pct"]):
        ax.annotate(f"static meets\ntarget: {pct:.0f}%", (tx, sy), textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=9, color="#dc2626")
    ax.set(xlabel="Target residual risk per driver (points)", ylabel="Mean staff cost g",
           title="Sensitivity to Risk Target", ylim=(5, 21)); ax.legend(loc="lower left")
    fig.suptitle("A* Prescriptive Engine vs Static Rule Baseline (held-out test set, high-risk students)", fontsize=19, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "astar_vs_static_cost.png"); plt.close(fig)


def fig_pathway(example, out):
    p, st = example["plan"], example["static"]
    fig, ax = plt.subplots(figsize=(17, 7.2)); ax.axis("off"); ax.set_xlim(0, 17); ax.set_ylim(0, 7.2)
    flags = ", ".join(f"{k} ({v:.0f} pts)" for k, v in example["flags"].items())
    ax.text(0.2, 6.85, f"Student {example['student_id']}: dropout probability {example['prob']:.1%}", fontsize=17, fontweight="bold")
    ax.text(0.2, 6.35, "Risk flags: " + flags, fontsize=11, color="#475569")
    n = len(p["steps"]); w = min(3.1, 16.4 / max(n, 1) - 0.25)
    palette = {"outreach": "#e0e7ff", "financial": "#fef3c7", "academic": "#d1fae5", "wellness": "#fce7f3", "escalation": "#fee2e2"}
    for i, s in enumerate(p["steps"]):
        x = 0.3 + i * (w + 0.25)
        ax.add_patch(FancyBboxPatch((x, 3.2), w, 2.7, boxstyle="round,pad=0.05", fc=palette.get(s["category"], "#f1f5f9"), ec="#334155", lw=1.5))
        ax.text(x + w / 2, 5.55, f"Step {s['step']}", ha="center", fontsize=10, color="#475569")
        ax.text(x + w / 2, 5.0, s["short_name"], ha="center", fontsize=12.5, fontweight="bold", wrap=True)
        ax.text(x + w / 2, 3.95, f"g(n)={s['g']:g}\nh(n)={s['h']:g}\nf(n)={s['f']:g}", ha="center", fontsize=11.5, family="monospace")
        if i < n - 1:
            ax.annotate("", xy=(x + w + 0.22, 4.55), xytext=(x + w + 0.03, 4.55), arrowprops=dict(arrowstyle="->", lw=2, color="#334155"))
    alt = next((a for a in p["alternatives"] if a["label"] == "Academic first"), None)
    ax.text(0.3, 2.55, f"A* optimal pathway: total staff cost {p['total_cost']:g}", fontsize=14, fontweight="bold", color="#4f46e5")
    ax.text(0.3, 1.95, f"Static if/else rules: {', '.join(a['short_name'] for a in st['actions'])}", fontsize=11, color="#dc2626")
    ax.text(0.3, 1.5, f"   unordered, total cost {st['total_cost']:g}" + ("" if st["goal_reached"] else "; does not reach the target residual risk"), fontsize=11, color="#dc2626")
    if alt:
        ax.text(0.3, 0.8, f"Rejected: {alt['label']} ({' → '.join(alt['sequence_names'])}), total {alt['total_cost']:g}", fontsize=11, color="#475569")
        ax.text(0.3, 0.45, textwrap.fill(alt["reason"], 150), fontsize=10, color="#64748b", style="italic", va="top")
    fig.savefig(out / "astar_example_pathway.png", bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------- main --
def main() -> dict:
    t0 = time.time()
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"savefig.dpi": 300, "axes.titleweight": "bold"})
    protocols = Protocols.from_json()
    s = protocols.settings
    data = prepare_data(C.DEFAULT_DATASET, save=False)
    engine = ShapEngine.from_artifacts()

    # --- probabilities for every student -------------------------------------
    X_active = transform_frame(data.preprocessor, data.raw_active)
    p_train, p_test = predict_proba(engine.model, data.X_train_full), predict_proba(engine.model, data.X_test)
    p_active = predict_proba(engine.model, X_active)
    scores = pd.concat([
        pd.DataFrame({"student_id": data.raw_train.student_id, "split": "train", "actual": data.raw_train.Target, "probability": p_train}),
        pd.DataFrame({"student_id": data.raw_test.student_id, "split": "test", "actual": data.raw_test.Target, "probability": p_test}),
        pd.DataFrame({"student_id": data.raw_active.student_id, "split": "active", "actual": "Enrolled", "probability": p_active}),
    ]).sort_values("student_id")
    scores["tier"] = scores.probability.apply(lambda p: tier(p, s))
    scores.round({"probability": 5}).to_csv(C.ARTIFACTS_DIR / "student_scores.csv", index=False)
    print(f"[1/5] Scored {len(scores)} students | tiers: {scores.tier.value_counts().to_dict()}")

    # --- SHAP: full test set (global) + high-risk active students -------------
    t = time.time()
    cache_test, cache_active = C.ARTIFACTS_DIR / "shap_test.npz", C.ARTIFACTS_DIR / "shap_active.npz"
    hi_active = np.where(p_active >= s["high_risk_probability"])[0]
    if cache_test.exists() and cache_active.exists() and np.array_equal(np.load(cache_active)["index"], hi_active):
        c = np.load(cache_test)                      # delete the .npz files to force recomputation
        out_test = {"shap": c["shap"], "base_value": float(c["base_value"]), "additivity_error": c["additivity_error"]}
        shap_active = np.load(cache_active)["shap"]
        print("      (using cached SHAP values)")
    else:
        out_test = engine.explain(data.X_test)
        shap_active = engine.explain(X_active[hi_active])["shap"] if len(hi_active) else np.zeros((0, len(C.ALL_FEATURES)))
        np.savez_compressed(cache_test, shap=out_test["shap"], base_value=out_test["base_value"],
                            additivity_error=out_test["additivity_error"], student_id=data.raw_test.student_id.to_numpy())
        np.savez_compressed(cache_active, shap=shap_active, index=hi_active)
    shap_test = out_test["shap"]
    importance = global_importance(shap_test)
    (C.ARTIFACTS_DIR / "shap_global.json").write_text(json.dumps({
        "base_value": out_test["base_value"], "n_samples": int(len(shap_test)),
        "mean_additivity_error": float(out_test["additivity_error"].mean()),
        "importance": importance}, indent=2), encoding="utf-8")
    print(f"[2/5] SHAP done in {time.time() - t:.0f}s | mean additivity error {out_test['additivity_error'].mean():.4f}")
    print("      top drivers:", ", ".join(f"{i['feature']} ({i['mean_abs_shap']:.3f})" for i in importance[:5]))

    # --- prescriptions --------------------------------------------------------
    hi_test = np.where(p_test >= s["high_risk_probability"])[0]
    test_records, active_records = [], []
    for i in hi_test:
        r = student_record(data.raw_test.iloc[i], shap_test[i], float(p_test[i]), protocols)
        r.update(student_id=int(data.raw_test.student_id.iloc[i]), prob=float(p_test[i]), split="test",
                 actual=data.raw_test.Target.iloc[i]); test_records.append(r)
    for k, i in enumerate(hi_active):
        r = student_record(data.raw_active.iloc[i], shap_active[k], float(p_active[i]), protocols)
        r.update(student_id=int(data.raw_active.student_id.iloc[i]), prob=float(p_active[i]), split="active", actual="Enrolled")
        active_records.append(r)
    summary_test, summary_active = summarise(test_records), summarise(active_records)
    print(f"[3/5] A* run on {len(test_records)} test + {len(active_records)} active high-risk students")

    # --- sensitivity sweep over the risk target --------------------------------
    sweep = {"target": [], "astar": [], "static": [], "static_goal_pct": [], "dean_pct": []}
    for target in (6.0, 8.0, 10.0, 12.0, 14.0):
        pr = protocols.with_overrides(settings={"target_residual_points": target})
        recs = []
        for r in test_records:
            fd = r["flags"]
            recs.append({**r, "plan": plan(fd, pr, with_alternatives=False), "static": static_plan(fd, pr)})
        sm = summarise(recs)
        for key, val in (("target", target), ("astar", sm["astar_mean_cost"]), ("static", sm["static_mean_cost"]),
                         ("static_goal_pct", sm["static_goal_reached_pct"]), ("dean_pct", sm["dean_escalation_pct"])):
            sweep[key].append(round(val, 3))
    print("[4/5] Sensitivity sweep done")

    # --- save -------------------------------------------------------------------
    compact = lambda r: {"student_id": r["student_id"], "split": r["split"], "actual": r["actual"],
                         "probability": round(r["prob"], 4), "flags": {k: round(v, 2) for k, v in r["flags"].items()},
                         "astar_cost": r["plan"]["total_cost"], "astar_steps": [x["action_id"] for x in r["plan"]["steps"]],
                         "static_cost": r["static"]["total_cost"], "static_effective_cost": r["static"]["effective_cost"],
                         "static_goal_reached": r["static"]["goal_reached"]}
    (C.ARTIFACTS_DIR / "prescriptive_results.json").write_text(json.dumps(
        [compact(r) for r in test_records + active_records], indent=1), encoding="utf-8")
    (C.ARTIFACTS_DIR / "prescriptive_summary.json").write_text(json.dumps({
        "settings": s, "test_set": summary_test, "active_pool": summary_active, "sensitivity": sweep}, indent=2), encoding="utf-8")

    savings = [r["static"]["total_cost"] - r["plan"]["total_cost"] for r in test_records if r["plan"]["steps"]]
    fig_shap_summary(shap_test, data.raw_test, C.FIGURES_DIR)
    fig_shap_bar(importance, C.FIGURES_DIR)
    fig_cost(summary_test, sweep, savings, C.FIGURES_DIR)
    cand = [r for r in test_records if "FINANCIAL_TUITION" in r["flags"] and r["plan"]["steps"]
            and any(f.startswith("ACADEMIC") for f in r["flags"]) and r["actual"] == "Dropout"
            and 3 <= len(r["plan"]["steps"]) <= 5 and r["plan"]["steps"][1]["action_id"] != "dean_escalation"]
    ex = sorted(cand, key=lambda r: -r["prob"])[0] if cand else test_records[0]
    ex["plan"] = plan(ex["flags"], protocols)                     # with rejected alternatives
    (C.ARTIFACTS_DIR / "example_prescription.json").write_text(json.dumps(
        {"student_id": ex["student_id"], "probability": ex["prob"], "flags": ex["flags"], "plan": ex["plan"], "static": ex["static"]}, indent=2), encoding="utf-8")
    fig_pathway(ex, C.FIGURES_DIR)
    print(f"[5/5] Figures + artifacts saved in {time.time() - t0:.0f}s total")

    st = summary_test; ll = st["like_for_like"]
    print(f"\nTEST SET: {st['n_needing_intervention']} high-risk students | mean flags {st['mean_flags_per_student']:.1f} | mean A* steps {st['mean_steps']:.1f}")
    print(f"  Mean staff cost  A* {st['astar_mean_cost']:.2f}  vs  static {st['static_mean_cost']:.2f}  (saved {st['mean_cost_saved']:.2f}, {st['pct_cost_saved']:.1f}%)")
    print(f"  A* cheaper {st['pct_students_astar_cheaper']:.0f}% | equal {st['pct_students_equal']:.0f}% | costlier {st['pct_students_astar_costlier']:.0f}%  (static reaches target for {st['static_goal_reached_pct']:.0f}%)")
    print(f"  Like-for-like (n={ll['n_students']}): A* {ll['astar_mean_cost']:.2f} vs static {ll['static_mean_cost']:.2f}  (saved {ll['pct_cost_saved']:.1f}%), A* never costlier: {ll['astar_never_costlier']}")
    print(f"  Financial-before-academic order respected: {st['financial_before_academic']}")
    print(f"  Mean A* runtime {st['mean_runtime_ms']:.2f} ms, {st['mean_nodes_expanded']:.1f} nodes expanded")
    return {"test": summary_test, "active": summary_active}


if __name__ == "__main__":
    main()
