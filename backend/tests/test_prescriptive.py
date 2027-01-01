"""Verifies A* optimality, heuristic admissibility, ordering logic and the extractor."""
import random

import pytest

from backend import config as C
from backend.a_star_planner import EPS, INF, Problem, Protocols, plan
from backend.risk_driver_extractor import (ACADEMIC_SEM1_FAILURE, ACADEMIC_SEM2_DECLINE,
                                           FINANCIAL_TUITION, SOCIOECONOMIC_VULNERABILITY,
                                           SPECIAL_SUPPORT_NEEDED, extract_risk_flags)
from backend.static_baseline import static_plan

PROTOCOLS = Protocols.from_json()
FLAGS = [FINANCIAL_TUITION, ACADEMIC_SEM1_FAILURE, ACADEMIC_SEM2_DECLINE,
         SOCIOECONOMIC_VULNERABILITY, SPECIAL_SUPPORT_NEEDED]


# ----------------------------------------------------------------- oracle ---
def brute_cost_to_go(problem: Problem, rem, applied, memo):
    """Exhaustive search over EVERY ordered action sequence (no pruning, no heuristic)."""
    if problem.is_goal(rem):
        return 0.0
    key = (rem, applied)
    if key in memo:
        return memo[key]
    best = INF
    for i in range(len(problem.actions)):
        if applied >> i & 1 or problem.prereq_mask[i] & applied != problem.prereq_mask[i]:
            continue
        new_rem, cost, _ = problem.apply(rem, applied, i)
        best = min(best, cost + brute_cost_to_go(problem, new_rem, applied | 1 << i, memo))
    memo[key] = best
    return best


def random_instance(rng: random.Random):
    k = rng.randint(1, 5)
    flags = {f: round(rng.uniform(3, 60), 2) for f in rng.sample(FLAGS, k)}
    return flags, rng.choice([6.0, 8.0, 10.0, 12.0])


# ------------------------------------------------------------- optimality ---
def test_astar_cost_equals_bruteforce_optimum():
    rng = random.Random(C.SEED)
    for _ in range(80):
        flags, target = random_instance(rng)
        problem = Problem(PROTOCOLS, flags, target)
        optimum = brute_cost_to_go(problem, problem.initial, 0, {})
        result = plan(flags, PROTOCOLS, target, with_alternatives=False)
        assert result["goal_reached"]
        assert result["total_cost"] == pytest.approx(optimum, abs=1e-6), (flags, target)


def test_heuristic_is_admissible_on_random_states():
    """h(n) must never exceed the true optimal remaining cost."""
    rng = random.Random(C.SEED + 1)
    checked = 0
    for _ in range(40):
        flags, target = random_instance(rng)
        problem = Problem(PROTOCOLS, flags, target)
        memo = {}
        for _ in range(25):                       # random walks produce arbitrary reachable states
            rem, applied = problem.initial, 0
            for _ in range(rng.randint(0, 5)):
                options = [i for i in range(len(problem.actions))
                           if not applied >> i & 1 and problem.prereq_mask[i] & applied == problem.prereq_mask[i]]
                if not options:
                    break
                i = rng.choice(options)
                rem, _, _ = problem.apply(rem, applied, i)
                applied |= 1 << i
            h = problem.heuristic(rem, applied)
            true_cost = brute_cost_to_go(problem, rem, applied, memo)
            if true_cost < INF:
                assert h <= true_cost + EPS, f"h={h} > true={true_cost}"
                checked += 1
            else:
                assert h == INF or h >= 0
    assert checked > 200


def test_heuristic_is_zero_at_goal_and_nonnegative():
    problem = Problem(PROTOCOLS, {FINANCIAL_TUITION: 4.0}, 10.0)
    assert problem.is_goal(problem.initial)
    assert problem.heuristic(problem.initial, 0) == 0


def test_path_f_values_never_exceed_optimal_cost():
    """With an admissible h, f(n) <= C* along the optimal path."""
    flags = {FINANCIAL_TUITION: 22.0, ACADEMIC_SEM2_DECLINE: 30.0, ACADEMIC_SEM1_FAILURE: 14.0}
    result = plan(flags, PROTOCOLS)
    for step in result["steps"]:
        assert step["f"] <= result["total_cost"] + EPS
    assert result["steps"][-1]["g"] == pytest.approx(result["total_cost"])
    assert result["steps"][-1]["h"] == 0


# ---------------------------------------------------------------- ordering ---
def test_financial_stabilisation_precedes_academic_tutoring():
    flags = {FINANCIAL_TUITION: 22.0, ACADEMIC_SEM2_DECLINE: 30.0}
    ids = [s["action_id"] for s in plan(flags, PROTOCOLS)["steps"]]
    fin = ids.index("financial_review") if "financial_review" in ids else ids.index("hardship_grant")
    for academic in ("peer_tutoring", "academic_advisor"):
        if academic in ids:
            assert fin < ids.index(academic)
    assert ids[0] == "warning_email"


def test_academic_first_is_listed_as_rejected_with_higher_cost():
    flags = {FINANCIAL_TUITION: 22.0, ACADEMIC_SEM2_DECLINE: 30.0}
    result = plan(flags, PROTOCOLS)
    academic = [a for a in result["alternatives"] if a["label"] == "Academic first"]
    assert academic and all(a["total_cost"] > result["total_cost"] for a in academic)
    assert all(a["decision"] == "Rejected" for a in academic)
    assert any(a["penalties_incurred"] > 0 for a in academic)


def test_dependency_penalty_makes_tutoring_first_more_expensive():
    problem = Problem(PROTOCOLS, {FINANCIAL_TUITION: 22.0, ACADEMIC_SEM2_DECLINE: 30.0}, 10.0)
    email, tutor = problem.aindex["warning_email"], problem.aindex["peer_tutoring"]
    rem, _, _ = problem.apply(problem.initial, 0, email)
    _, cost_blocked, pen = problem.apply(rem, 1 << email, tutor)
    assert pen and cost_blocked > PROTOCOLS.actions["peer_tutoring"].g
    clear = Problem(PROTOCOLS, {ACADEMIC_SEM2_DECLINE: 30.0}, 10.0)
    _, cost_free, pen2 = clear.apply(clear.initial, 1 << clear.aindex["warning_email"], clear.aindex["peer_tutoring"])
    assert not pen2 and cost_free == PROTOCOLS.actions["peer_tutoring"].g


def test_prerequisite_email_always_first():
    for flags in ({SOCIOECONOMIC_VULNERABILITY: 25.0}, {SPECIAL_SUPPORT_NEEDED: 18.0, FINANCIAL_TUITION: 30.0}):
        assert plan(flags, PROTOCOLS)["steps"][0]["action_id"] == "warning_email"


# ------------------------------------------------------- static comparison ---
def test_astar_never_costs_more_than_a_feasible_static_plan():
    rng = random.Random(C.SEED + 2)
    compared = 0
    for _ in range(120):
        flags, target = random_instance(rng)
        static = static_plan(flags, PROTOCOLS, target)
        if static["goal_reached"]:
            a_star = plan(flags, PROTOCOLS, target, with_alternatives=False)
            assert a_star["total_cost"] <= static["effective_cost"] + EPS
            compared += 1
    assert compared > 30


def test_static_baseline_is_unordered_union_of_rules():
    flags = {FINANCIAL_TUITION: 20.0, ACADEMIC_SEM1_FAILURE: 15.0, ACADEMIC_SEM2_DECLINE: 30.0}
    s = static_plan(flags, PROTOCOLS)
    ids = [a["action_id"] for a in s["actions"]]
    assert len(ids) == len(set(ids))
    assert {"financial_review", "hardship_grant", "academic_advisor", "peer_tutoring"} <= set(ids)
    assert s["total_cost"] == sum(PROTOCOLS.actions[i].g for i in ids)
    assert s["ordered"] is False


# ------------------------------------------------------------- edge cases ---
def test_no_flags_gives_empty_plan():
    r = plan({}, PROTOCOLS)
    assert r["steps"] == [] and r["total_cost"] == 0 and r["goal_reached"]


def test_flags_already_below_target_need_no_action():
    r = plan({FINANCIAL_TUITION: 6.0}, PROTOCOLS, target=10.0)
    assert r["steps"] == [] and r["total_cost"] == 0


def test_unreachable_flag_is_reported_not_crashing():
    r = plan({ACADEMIC_SEM2_DECLINE: 5000.0, FINANCIAL_TUITION: 20.0}, PROTOCOLS)
    assert ACADEMIC_SEM2_DECLINE in r["unreachable_flags"]
    assert r["goal_reached"] and r["note"]


def test_cost_overrides_change_the_optimal_pathway():
    flags = {FINANCIAL_TUITION: 22.0}
    base = [s["action_id"] for s in plan(flags, PROTOCOLS)["steps"]]
    assert "financial_review" in base
    pricey = PROTOCOLS.with_overrides(costs={"financial_review": 30})
    changed = [s["action_id"] for s in plan(flags, pricey)["steps"]]
    assert "financial_review" not in changed
    assert plan(flags, pricey)["total_cost"] > plan(flags, PROTOCOLS)["total_cost"]
    assert PROTOCOLS.actions["financial_review"].g == 4          # original untouched


def test_stricter_target_never_reduces_cost():
    flags = {ACADEMIC_SEM2_DECLINE: 35.0, FINANCIAL_TUITION: 18.0}
    costs = [plan(flags, PROTOCOLS, target=t, with_alternatives=False)["total_cost"] for t in (14, 10, 6)]
    assert costs == sorted(costs)


def test_plan_is_deterministic():
    flags = {FINANCIAL_TUITION: 22.0, ACADEMIC_SEM2_DECLINE: 30.0, SOCIOECONOMIC_VULNERABILITY: 12.0}
    a, b = plan(flags, PROTOCOLS), plan(flags, PROTOCOLS)
    assert [s["action_id"] for s in a["steps"]] == [s["action_id"] for s in b["steps"]]


# --------------------------------------------------------------- extractor ---
def healthy_values():
    v = {f: 0.0 for f in C.ALL_FEATURES}
    v.update({"Tuition fees up to date": 1, "Scholarship holder": 1, "Age at enrollment": 19,
              "Curricular units 1st sem (enrolled)": 6, "Curricular units 1st sem (approved)": 6,
              "Curricular units 1st sem (grade)": 14, "Curricular units 2nd sem (enrolled)": 6,
              "Curricular units 2nd sem (approved)": 6, "Curricular units 2nd sem (grade)": 14})
    return v


def zero_shap():
    return {f: 0.0 for f in C.ALL_FEATURES}


def test_financial_flag_requires_both_condition_and_positive_shap():
    v, s = healthy_values(), zero_shap()
    v["Tuition fees up to date"] = 0
    assert extract_risk_flags(v, s) == []                       # condition but no SHAP
    s["Tuition fees up to date"] = 0.12
    flags = extract_risk_flags(v, s)
    assert [f.flag for f in flags] == [FINANCIAL_TUITION]
    assert flags[0].severity == pytest.approx(12.0)             # 0.12 prob = 12 risk points
    v["Tuition fees up to date"] = 1
    assert extract_risk_flags(v, s) == []                       # SHAP but no risk condition


def test_academic_flags_detect_failure_and_decline():
    v, s = healthy_values(), zero_shap()
    v.update({"Curricular units 1st sem (approved)": 1, "Curricular units 2nd sem (approved)": 0,
              "Curricular units 2nd sem (grade)": 0})
    s.update({"Curricular units 1st sem (approved)": 0.08, "Curricular units 2nd sem (approved)": 0.20})
    names = {f.flag for f in extract_risk_flags(v, s)}
    assert {ACADEMIC_SEM1_FAILURE, ACADEMIC_SEM2_DECLINE} <= names


def test_negative_shap_never_creates_severity():
    v, s = healthy_values(), zero_shap()
    v["Debtor"] = 1
    s["Debtor"] = -0.3
    assert extract_risk_flags(v, s) == []


def test_socioeconomic_and_special_support_flags():
    v, s = healthy_values(), zero_shap()
    v.update({"Displaced": 1, "Scholarship holder": 0, "International": 1,
              "Educational special needs": 1, "Age at enrollment": 31})
    s.update({"Displaced": 0.05, "Scholarship holder": 0.04, "International": 0.03,
              "Educational special needs": 0.03, "Age at enrollment": 0.02})
    flags = {f.flag: f for f in extract_risk_flags(v, s)}
    assert flags[SOCIOECONOMIC_VULNERABILITY].severity == pytest.approx(9.0)
    assert flags[SPECIAL_SUPPORT_NEEDED].severity == pytest.approx(8.0)


def test_min_severity_filters_weak_flags():
    v, s = healthy_values(), zero_shap()
    v["Debtor"] = 1
    s["Debtor"] = 0.02
    assert extract_risk_flags(v, s, min_severity=5.0) == []
    assert len(extract_risk_flags(v, s, min_severity=1.0)) == 1
