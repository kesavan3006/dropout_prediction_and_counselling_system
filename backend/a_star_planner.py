"""A* heuristic search over the institutional counseling state-space graph.

State   : (set of interventions already applied, remaining severity per risk flag)
Action  : a counseling intervention with staff cost g and per-flag effects
Goal    : every flag's remaining severity <= target residual threshold
f(n)    : g(n) + h(n)

Admissible heuristic
--------------------
For each unresolved flag we solve a RELAXED single-flag problem exactly: the
cheapest subset of still-unapplied actions that would bring that flag under the
target, using BEST-CASE effects (no dependency penalties, no extra costs, no
prerequisite email). Because the relaxation can only make things cheaper, the
value is a lower bound on the true remaining cost of that flag. One action can
serve several flags, so we take the MAX over flags (not the sum), which keeps the
bound admissible. Reopening of closed nodes is enabled so optimality also holds
if h is not consistent.
"""
from __future__ import annotations

import copy
import heapq
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from backend import config as C

EPS = 1e-9
INF = float("inf")


# =========================================================== protocol model ==
@dataclass
class Action:
    id: str
    name: str
    short: str
    category: str
    g: float
    prerequisites: list[str]
    effects: dict[str, float]
    description: str = ""


@dataclass
class Protocols:
    settings: dict
    actions: dict[str, Action]
    dependencies: list[dict]
    static_rules: dict[str, list[str]]
    version: int = 1

    @property
    def target(self) -> float:
        return float(self.settings["target_residual_points"])

    @classmethod
    def from_dict(cls, raw: dict) -> "Protocols":
        actions = {a["id"]: Action(a["id"], a["name"], a.get("short", a["name"]), a.get("category", "other"),
                                   float(a["g"]), list(a.get("prerequisites", [])),
                                   {k: float(v) for k, v in a["effects"].items()}, a.get("description", ""))
                   for a in raw["actions"]}
        for a in actions.values():
            for pre in a.prerequisites:
                if pre not in actions:
                    raise ValueError(f"Action '{a.id}' has unknown prerequisite '{pre}'")
        return cls(dict(raw["settings"]), actions, list(raw.get("dependencies", [])),
                   {k: list(v) for k, v in raw.get("static_rules", {}).items()}, raw.get("version", 1))

    @classmethod
    def from_json(cls, path: str | Path = C.PROTOCOLS_PATH) -> "Protocols":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return {
            "version": self.version, "settings": dict(self.settings),
            "actions": [{"id": a.id, "name": a.name, "short": a.short, "category": a.category, "g": a.g,
                         "prerequisites": list(a.prerequisites), "description": a.description,
                         "effects": dict(a.effects)} for a in self.actions.values()],
            "dependencies": copy.deepcopy(self.dependencies),
            "static_rules": copy.deepcopy(self.static_rules),
        }

    def with_overrides(self, costs: dict[str, float] | None = None,
                       settings: dict | None = None) -> "Protocols":
        """Return a copy with edited action costs / settings (used by the admin UI)."""
        new = Protocols.from_dict(self.to_dict())
        for aid, g in (costs or {}).items():
            if aid not in new.actions:
                raise KeyError(f"Unknown action '{aid}'")
            if g < 0:
                raise ValueError("Action cost must be non-negative")
            new.actions[aid].g = float(g)
        for k, v in (settings or {}).items():
            if k not in new.settings:
                raise KeyError(f"Unknown setting '{k}'")
            new.settings[k] = float(v)
        return new


# ================================================================= problem ==
class Problem:
    """A single student's search problem (flags -> severities)."""

    def __init__(self, protocols: Protocols, flags: dict[str, float], target: float | None = None):
        self.protocols = protocols
        self.target = protocols.target if target is None else float(target)
        self.flag_ids = [f for f, s in sorted(flags.items(), key=lambda kv: (-kv[1], kv[0])) if s > 0]
        self.flag_index = {f: i for i, f in enumerate(self.flag_ids)}
        self.initial = tuple(round(float(flags[f]), 6) for f in self.flag_ids)
        self.actions = list(protocols.actions.values())
        self.aindex = {a.id: i for i, a in enumerate(self.actions)}
        self.prereq_mask = [sum(1 << self.aindex[p] for p in a.prerequisites) for a in self.actions]
        self.deps = [[d for d in protocols.dependencies if d["action"] == a.id] for a in self.actions]
        # per-flag relaxed subsets: (cost, mask, remaining-multiplier), cheapest first
        self._subsets = [self._relaxed_subsets(f) for f in self.flag_ids]
        # a flag is unreachable if even all actions together cannot get it under target
        self.unreachable = {f for k, f in enumerate(self.flag_ids)
                            if self.initial[k] > self.target + EPS
                            and not any(self.initial[k] * m <= self.target + EPS for _, _, m in self._subsets[k])}
        self.goal_flags = [k for k, f in enumerate(self.flag_ids) if f not in self.unreachable]
        self._hcache: dict = {}

    def _relaxed_subsets(self, flag: str) -> list[tuple[float, int, float]]:
        rel = [(i, a.g, a.effects[flag]) for i, a in enumerate(self.actions) if a.effects.get(flag, 0) > 0]
        out = []
        for r in range(len(rel) + 1):
            for combo in itertools.combinations(rel, r):
                mask = sum(1 << i for i, _, _ in combo)
                out.append((sum(g for _, g, _ in combo), mask, math.prod(1 - e for _, _, e in combo)))
        out.sort(key=lambda t: (t[0], bin(t[1]).count("1")))
        return out

    # ---- search primitives -------------------------------------------------
    def is_goal(self, rem: tuple) -> bool:
        return all(rem[k] <= self.target + EPS for k in self.goal_flags)

    def heuristic(self, rem: tuple, applied: int) -> float:
        key = (applied, rem)
        hit = self._hcache.get(key)
        if hit is not None:
            return hit
        best = 0.0
        for k in self.goal_flags:
            if rem[k] <= self.target + EPS:
                continue
            need = INF
            for cost, mask, mult in self._subsets[k]:
                if mask & applied == 0 and rem[k] * mult <= self.target + EPS:
                    need = cost
                    break
            best = max(best, need)           # MAX over flags keeps h admissible
        self._hcache[key] = best
        return best

    def applicable(self, rem: tuple, applied: int) -> list[int]:
        out = []
        for i, a in enumerate(self.actions):
            if applied >> i & 1 or self.prereq_mask[i] & applied != self.prereq_mask[i]:
                continue
            useful = any(a.effects.get(f, 0) > 0 and rem[k] > self.target + EPS
                         for k, f in enumerate(self.flag_ids))
            gates = any((not applied >> j & 1) and (self.prereq_mask[j] >> i & 1)
                        for j in range(len(self.actions)))
            if useful or gates:
                out.append(i)
        return out

    def apply(self, rem: tuple, applied: int, i: int) -> tuple[tuple, float, list[dict]]:
        """Transition model: returns (new remaining, step cost, penalties triggered)."""
        a = self.actions[i]
        mult, extra, penalties = 1.0, 0.0, []
        for dep in self.deps[i]:
            k = self.flag_index.get(dep["blocked_by_flag"])
            if k is not None and rem[k] > self.target + EPS:
                mult *= dep["effectiveness_multiplier"]
                extra += dep["extra_cost"]
                penalties.append({"blocked_by_flag": dep["blocked_by_flag"],
                                  "effectiveness_multiplier": dep["effectiveness_multiplier"],
                                  "extra_cost": dep["extra_cost"], "reason": dep.get("reason", "")})
        new = list(rem)
        for k, f in enumerate(self.flag_ids):
            e = a.effects.get(f, 0.0)
            if e > 0:
                new[k] = round(rem[k] * (1 - e * mult), 6)
        return tuple(new), a.g + extra, penalties


@dataclass
class Node:
    g: float
    h: float
    rem: tuple
    applied: int
    parent: "Node | None" = None
    action: int | None = None
    step_cost: float = 0.0
    penalties: list = field(default_factory=list)

    @property
    def f(self) -> float:
        return self.g + self.h


# ================================================================== search ==
def _astar(problem: Problem, start: Node, stats: dict) -> Node | None:
    counter = itertools.count()
    heap = [(start.f, start.h, next(counter), start)]
    best_g = {(start.applied, start.rem): start.g}
    while heap:
        _, _, _, node = heapq.heappop(heap)
        if node.g > best_g.get((node.applied, node.rem), INF) + EPS:
            continue                                   # stale entry
        if problem.is_goal(node.rem):
            return node
        stats["expanded"] += 1
        for i in problem.applicable(node.rem, node.applied):
            rem, cost, pen = problem.apply(node.rem, node.applied, i)
            applied = node.applied | (1 << i)
            h = problem.heuristic(rem, applied)
            if h == INF:
                continue                               # dead end
            g = node.g + cost
            key = (applied, rem)
            if g < best_g.get(key, INF) - EPS:         # reopening allowed
                best_g[key] = g
                stats["generated"] += 1
                heapq.heappush(heap, (g + h, h, next(counter),
                                      Node(g, h, rem, applied, node, i, cost, pen)))
    return None


def _path(node: Node) -> list[Node]:
    out = []
    while node is not None:
        out.append(node)
        node = node.parent
    return out[::-1]


def _root(problem: Problem) -> Node:
    return Node(0.0, problem.heuristic(problem.initial, 0), problem.initial, 0)


def _step_reasoning(problem: Problem, prev: Node, node: Node, applied_before: int) -> str:
    a = problem.actions[node.action]
    parts = []
    changes = []
    for k, f in enumerate(problem.flag_ids):
        drop = prev.rem[k] - node.rem[k]
        if drop >= 0.5:
            changes.append(f"{f} {prev.rem[k]:.1f}→{node.rem[k]:.1f} pts")
    if changes:
        parts.append("Reduces " + "; ".join(changes) + ".")
    if node.penalties:
        p = node.penalties[0]
        parts.append(f"Runs at ×{math.prod(x['effectiveness_multiplier'] for x in node.penalties):.2f} effectiveness "
                     f"(+{sum(x['extra_cost'] for x in node.penalties):g} cost) because "
                     f"{p['blocked_by_flag']} is still unresolved.")
    else:
        for dep in problem.deps[node.action]:
            k = problem.flag_index.get(dep["blocked_by_flag"])
            if k is not None:
                parts.append(f"Scheduled after {dep['blocked_by_flag']} was cleared, so it runs at full effectiveness.")
                break
    if not a.prerequisites and node.action is not None and a.id == "warning_email":
        parts.insert(0, "Mandatory first contact that unlocks all staffed interventions.")
    newly = [f for k, f in enumerate(problem.flag_ids)
             if prev.rem[k] > problem.target + EPS >= node.rem[k]]
    if newly:
        parts.append("Neutralizes " + ", ".join(newly) + ".")
    return " ".join(parts) if parts else "Required step in the cheapest feasible pathway."


def _step_dict(problem: Problem, idx: int, prev: Node, node: Node) -> dict:
    a = problem.actions[node.action]
    return {
        "step": idx, "action_id": a.id, "action_name": a.name, "short_name": a.short,
        "category": a.category, "base_cost": a.g, "step_cost": node.step_cost,
        "penalty": node.penalties[0] if node.penalties else None,
        "g": round(node.g, 4), "h": round(node.h, 4), "f": round(node.f, 4),
        "remaining_after": {f: round(node.rem[k], 3) for k, f in enumerate(problem.flag_ids)},
        "reasoning": _step_reasoning(problem, prev, node, prev.applied),
    }


def _sequence_summary(problem: Problem, nodes: list[Node]) -> tuple[list[str], list[dict]]:
    ids = [problem.actions[n.action].id for n in nodes[1:]]
    pens = [p for n in nodes[1:] for p in n.penalties]
    return ids, pens


def _alternatives(problem: Problem, path: list[Node], optimal_cost: float, limit: int = 5) -> list[dict]:
    """Rejected paths: branch at the first node with more than one useful move."""
    branch_at = None
    for idx, node in enumerate(path[:-1]):
        options = problem.applicable(node.rem, node.applied)
        if len(options) > 1:
            branch_at = (idx, node, options)
            break
    if branch_at is None:
        return []
    idx, node, options = branch_at
    chosen = path[idx + 1].action
    prefix_ids = [problem.actions[n.action].id for n in path[1:idx + 1]]
    labels = {"financial": "Financial first", "academic": "Academic first", "wellness": "Wellness first",
              "escalation": "Escalation first", "outreach": "Outreach first"}
    alts = []
    for i in options:
        if i == chosen:
            continue
        rem, cost, pen = problem.apply(node.rem, node.applied, i)
        applied = node.applied | (1 << i)
        h = problem.heuristic(rem, applied)
        if h == INF:
            continue
        child = Node(node.g + cost, h, rem, applied, node, i, cost, pen)
        stats = {"expanded": 0, "generated": 0}
        goal = _astar(problem, child, stats)
        if goal is None:
            continue
        nodes = _path(goal)
        ids, pens = _sequence_summary(problem, nodes)
        a = problem.actions[i]
        delta = goal.g - optimal_cost
        if pen:
            reason = (f"{a.short} before {pen[0]['blocked_by_flag']} is cleared runs at "
                      f"×{pen[0]['effectiveness_multiplier']:.2f} effectiveness and costs +{pen[0]['extra_cost']:g} extra "
                      f"(g={child.g:g}, h={h:g}, f={child.f:g}); best completion costs {goal.g:g} vs {optimal_cost:g}.")
        elif delta > EPS:
            reason = (f"Higher total staff cost: best completion after starting with {a.short} is "
                      f"{goal.g:g} vs {optimal_cost:g} (+{delta:g}).")
        else:
            reason = "Ties with the selected pathway on total cost; kept the one found first."
        alts.append({
            "label": labels.get(a.category, a.short), "first_action_id": a.id, "first_action_name": a.name,
            "sequence": ids, "sequence_names": [problem.actions[problem.aindex[x]].short for x in ids],
            "decision_node": {"g": round(child.g, 4), "h": round(child.h, 4), "f": round(child.f, 4)},
            "total_cost": round(goal.g, 4), "extra_cost_vs_optimal": round(delta, 4),
            "penalties_incurred": len(pens), "reason": reason, "decision": "Rejected" if delta > EPS else "Tie",
        })
    alts.sort(key=lambda d: (d["total_cost"], d["decision_node"]["f"]))
    return alts[:limit]


# ================================================================== public ==
def plan(flags: dict[str, float], protocols: Protocols | None = None,
         target: float | None = None, with_alternatives: bool = True) -> dict:
    """Run A* for one student. `flags` maps flag id -> severity (risk points)."""
    protocols = protocols or Protocols.from_json()
    t0 = time.perf_counter()
    problem = Problem(protocols, flags, target)
    initial = {f: float(flags[f]) for f in problem.flag_ids}
    base = {
        "target_residual_points": problem.target, "flags": initial,
        "unreachable_flags": sorted(problem.unreachable),
    }
    root = _root(problem)
    if problem.is_goal(root.rem):
        return {**base, "goal_reached": True, "total_cost": 0.0, "steps": [], "alternatives": [],
                "initial_node": {"g": 0.0, "h": 0.0, "f": 0.0}, "residual": initial,
                "stats": {"expanded": 0, "generated": 0, "runtime_ms": 0.0},
                "note": "All flagged drivers are already below the target residual risk; no intervention needed."}
    stats = {"expanded": 0, "generated": 0}
    goal = _astar(problem, root, stats)
    stats["runtime_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    if goal is None:
        return {**base, "goal_reached": False, "total_cost": 0.0, "steps": [], "alternatives": [],
                "initial_node": {"g": 0.0, "h": round(root.h, 4), "f": round(root.h, 4)},
                "residual": initial, "stats": stats, "note": "No feasible pathway reaches the target."}
    nodes = _path(goal)
    steps = [_step_dict(problem, i, nodes[i - 1], nodes[i]) for i in range(1, len(nodes))]
    alts = _alternatives(problem, nodes, goal.g) if with_alternatives else []
    stats["runtime_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    note = ""
    if problem.unreachable:
        note = ("Residual risk remains for " + ", ".join(sorted(problem.unreachable)) +
                " even after every available intervention; manual escalation recommended.")
    return {**base, "goal_reached": True, "total_cost": round(goal.g, 4), "steps": steps, "alternatives": alts,
            "initial_node": {"g": 0.0, "h": round(root.h, 4), "f": round(root.f, 4)},
            "residual": {f: round(goal.rem[k], 3) for k, f in enumerate(problem.flag_ids)},
            "stats": stats, "note": note}
