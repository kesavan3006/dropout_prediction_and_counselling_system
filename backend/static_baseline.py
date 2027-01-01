"""ADPoCS-style static rule mapper (the baseline A* is compared against).

For every matched risk flag a fixed lookup table emits its interventions. There
is no cost awareness, no severity awareness and no ordering: the output is an
unordered union of the matched rules (plus the standard warning e-mail, so the
comparison does not favour A* through a missing prerequisite).

Two costs are reported:
  total_cost      sum of the nominal staff costs g of the recommended actions
                  (the figure the spec asks to compare against A* total g);
  effective_cost  the same actions executed in the order listed, under the SAME
                  transition model as A* (dependency penalties included), plus
                  whether the target residual risk is actually reached.
"""
from __future__ import annotations

from backend.a_star_planner import EPS, Problem, Protocols
from backend.risk_driver_extractor import ALL_FLAGS


def static_plan(flags: dict[str, float], protocols: Protocols | None = None,
                target: float | None = None) -> dict:
    protocols = protocols or Protocols.from_json()
    problem = Problem(protocols, flags, target)
    matched = [f for f in ALL_FLAGS if flags.get(f, 0) > 0]           # fixed rule order, not severity order
    if not matched:
        return {"actions": [], "total_cost": 0.0, "effective_cost": 0.0, "goal_reached": True,
                "residual": {}, "ordered": False, "matched_flags": []}
    ids = ["warning_email"]
    for flag in matched:
        for aid in protocols.static_rules.get(flag, []):
            if aid not in ids:
                ids.append(aid)
    nominal = sum(protocols.actions[a].g for a in ids)

    rem, applied, effective, penalties = problem.initial, 0, 0.0, 0
    for aid in ids:
        i = problem.aindex[aid]
        rem, cost, pen = problem.apply(rem, applied, i)
        applied |= 1 << i
        effective += cost
        penalties += len(pen)
    reached = all(rem[k] <= problem.target + EPS for k in range(len(rem)))
    return {
        "matched_flags": matched, "ordered": False,
        "actions": [{"action_id": a, "action_name": protocols.actions[a].name,
                     "short_name": protocols.actions[a].short, "g": protocols.actions[a].g} for a in ids],
        "total_cost": float(nominal), "effective_cost": round(effective, 4),
        "penalties_incurred": penalties, "goal_reached": bool(reached),
        "residual": {f: round(rem[k], 3) for k, f in enumerate(problem.flag_ids)},
    }
