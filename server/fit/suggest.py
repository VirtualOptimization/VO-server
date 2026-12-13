"""최소 이동 제안: 새 가구 자리는 그대로 두고, 다른 가구를 가장 적게 옮겨 판정을 통과시키는 안을 찾는다.

- 옮겨 보는 가구: 새 가구(focus)와 같은 문제에 걸린 가구만. 벽에 단 가구는 옮기지 않는다.
- 옮기는 방법: 회전은 그대로 두고 8방향으로 5cm씩 최대 2m까지 민다. 짝인 의자는 책상과 함께 움직인다.
- 통과 기준: 즉시 판정(_judge)을 그대로 쓴다. 새 가구의 판정이 나아져야 하고,
  방의 다른 곳에 원래 없던 문제가 생기거나 원래 문제가 더 나빠지면 안 된다.
- 순서: 새 가구가 초록이 되는 안 → 옮기는 가구 수가 적은 안 → 이동 거리가 짧은 안.

한 가구만 옮겨서 초록이 안 되면 두 가구를 옮겨 본다. 전체 계산은 시간 제한 안에서 멈춘다.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from server.fit import criteria as C
from server.fit.judge import _doors, _judge, _scene, _scene_at, _Scene
from workers.optimizer.layout import CanonicalLayoutOptimizer
from workers.optimizer.scoring import PROBE_STEP_M, _footprints, _protrusion

MAX_SHIFT_M = 2.0
MAX_SUGGESTIONS = 3
DEADLINE_S = 8.0
_PAIR_SEEDS = 4  # 두 가구를 옮길 때 첫 가구 후보 수

_DIRECTIONS = [
    np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)]) for k in range(8)
]

FITS = "fits"
MOVE_OTHERS = "move_others"
NO_FIT = "no_fit"


@dataclass
class _Plan:
    coords: np.ndarray
    movers: tuple[int, ...]   # 사용자가 옮길 가구 (짝 의자 제외)
    distance: float           # 옮기는 거리 합 (m)
    after: dict[str, Any]

    @property
    def rank(self) -> tuple:
        return (-C.LEVEL_ORDER[self.after["level"]], len(self.movers), round(self.distance, 3))


def _key(issue: dict[str, Any]) -> tuple:
    if issue["code"] == C.COLLISION.code:
        return (issue["code"], frozenset(issue["items"]))
    return (issue["code"], issue["items"][0])


def _elsewhere(result: dict[str, Any]) -> dict[tuple, int]:
    """Issues that do not involve the new piece, by key → level order."""
    return {_key(it): C.LEVEL_ORDER[it["level"]] for it in result["issues"] if not it["involves_focus"]}


def _no_new_problems(after: dict[str, Any], baseline: dict[tuple, int]) -> bool:
    return all(k in baseline and order >= baseline[k] for k, order in _elsewhere(after).items())


class _Search:
    def __init__(self, problem: dict[str, Any], focus_id: str, deadline: float):
        self.scene: _Scene = _scene(problem)
        self.optimizer: CanonicalLayoutOptimizer = self.scene.optimizer
        self.focus_id = focus_id
        self.focus = self.scene.ids.index(focus_id)
        self.deadline = deadline
        self.before = _judge(self.scene, focus_id)
        self.baseline = _elsewhere(self.before)
        self.doors = [zone for _, zone in _doors(self.scene)]

    def expired(self) -> bool:
        return time.perf_counter() > self.deadline

    def movers(self) -> list[int]:
        """Pieces caught in the new piece's problems that the user can move."""
        index = {identifier: k for k, identifier in enumerate(self.scene.ids)}
        found: list[int] = []
        for issue in self.before["issues"]:
            if not issue["involves_focus"]:
                continue
            for identifier in issue["items"]:
                k = index.get(identifier)
                if k is None or k == self.focus or k in found:
                    continue
                if self.optimizer._is_wall_mounted(k) or self.scene.items[k].get("pinned"):
                    continue
                found.append(k)
        return found

    def _carried(self, j: int) -> list[int]:
        """`j` and the chairs that move with it."""
        support = self.scene.items[j].get("id")
        return [j] + [
            k for k, f in enumerate(self.scene.items) if f.get("type") == "chair" and f.get("pair_with") == support
        ]

    def _fits_alone(self, coords: np.ndarray, moved: list[int]) -> bool:
        """Cheap check before judging: the moved pieces stay in the room, off the doors and off other pieces."""
        footprints = _footprints(self.optimizer, coords)
        for m in moved:
            if _protrusion(self.optimizer, footprints[m]) > C.TOLERANCE_M:
                return False
            if any(CanonicalLayoutOptimizer._sat_penetration(zone, footprints[m]) > C.TOLERANCE_M for zone in self.doors):
                return False
            for k in range(len(footprints)):
                if k in moved or self.optimizer._vertically_apart(m, k) or self.scene.related(m, k):
                    continue
                if CanonicalLayoutOptimizer._sat_penetration(footprints[m], footprints[k]) > C.TOLERANCE_M:
                    return False
        return True

    def slide(self, coords: np.ndarray, j: int, movers: tuple[int, ...], distance: float) -> list[_Plan]:
        """Move piece `j` from `coords` along each direction; keep the first pose that helps, per direction.

        Returns every helpful pose found, so a later step can build on poses that only partly help.
        """
        carried = self._carried(j)
        before_order = C.LEVEL_ORDER[self.before["level"]]
        plans: list[_Plan] = []
        open_directions = set(range(len(_DIRECTIONS)))
        steps = int(round(MAX_SHIFT_M / PROBE_STEP_M))
        for step in range(1, steps + 1):
            shift = step * PROBE_STEP_M
            for d in sorted(open_directions):
                if self.expired():
                    return plans
                x, y = coords[j, :2] + _DIRECTIONS[d] * shift
                moved = self.optimizer._move_with_paired_chairs(coords, j, float(x), float(y), float(coords[j, 3]))
                if not self._fits_alone(moved, carried):
                    continue
                after = _judge(_scene_at(self.optimizer, moved), self.focus_id)
                if not _no_new_problems(after, self.baseline):
                    continue
                cleared = all(self.scene.ids[j] not in it["items"] for it in after["issues"] if it["involves_focus"])
                if C.LEVEL_ORDER[after["level"]] > before_order or cleared:
                    plans.append(_Plan(moved, movers + (j,), distance + shift, after))
                    open_directions.discard(d)
            if not open_directions:
                break
        return plans


def _improves(plan: _Plan, before: dict[str, Any]) -> bool:
    return C.LEVEL_ORDER[plan.after["level"]] > C.LEVEL_ORDER[before["level"]]


def _pick(plans: list[_Plan]) -> list[_Plan]:
    """Best plans, at most one per set of moved pieces first, then the rest by rank."""
    ordered = sorted(plans, key=lambda p: p.rank)
    chosen, seen = [], set()
    for plan in ordered:
        if frozenset(plan.movers) not in seen:
            chosen.append(plan)
            seen.add(frozenset(plan.movers))
    for plan in ordered:
        if all(plan is not c for c in chosen):
            chosen.append(plan)
    return sorted(chosen[:MAX_SUGGESTIONS], key=lambda p: p.rank)


def _message(search: _Search, plan: _Plan) -> str:
    names = [search.scene.names[j] for j in plan.movers]
    if len(names) == 1:
        what = f"{C.josa(names[0], '을/를')} {round(plan.distance * 100)}cm"
    else:
        what = f"{C.josa(names[0], '과/와')} {C.josa(names[1], '을/를')}"
    if plan.after["level"] == C.OK:
        return f"{what} 옮기면 들어가요"
    return f"{what} 옮기면 놓을 수는 있지만 빠듯해요"


def _moves(search: _Search, plan: _Plan) -> list[dict[str, Any]]:
    start = search.scene.coords
    moves = []
    for k in range(len(search.scene.items)):
        offset = plan.coords[k, :2] - start[k, :2]
        distance = float(np.linalg.norm(offset))
        if distance < 1e-6:
            continue
        moves.append({
            "index": k,
            "identifier": search.scene.ids[k],
            "name": search.scene.names[k],
            "offset": [float(offset[0]), float(offset[1])],
            "distance_m": round(distance, 2),
            "carried": k not in plan.movers,
        })
    return moves


def suggest_problem(problem: dict[str, Any], focus_id: str, deadline_s: float = DEADLINE_S) -> dict[str, Any]:
    """Find the smallest moves of other pieces that make the new piece `focus_id` fit.

    Offsets are in room (canonical) coordinates; the caller converts them to the app's frame.
    """
    search = _Search(problem, focus_id, time.perf_counter() + deadline_s)
    before = search.before
    if before["level"] == C.OK:
        return {"verdict": FITS, "message": before["message"], "before": before, "suggestions": [], "timed_out": False}

    start = search.scene.coords
    movers = search.movers()
    singles: dict[int, list[_Plan]] = {j: search.slide(start, j, (), 0.0) for j in movers}
    plans = [p for found in singles.values() for p in found if _improves(p, before)]

    if not any(p.after["level"] == C.OK for p in plans):
        for a, b in itertools.permutations(movers, 2):
            seeds = sorted(singles[a], key=lambda p: p.distance)[:_PAIR_SEEDS]
            for seed in seeds:
                if search.expired():
                    break
                plans += [p for p in search.slide(seed.coords, b, seed.movers, seed.distance) if _improves(p, before)]

    chosen = _pick(plans)
    suggestions = [{"message": _message(search, p), "moves": _moves(search, p), "after": p.after} for p in chosen]
    if suggestions:
        verdict, message = MOVE_OTHERS, suggestions[0]["message"]
    elif before["level"] == C.CAUTION:
        verdict, message = FITS, before["message"]
    else:
        verdict, message = NO_FIT, "다른 가구를 옮겨도 자리가 나지 않아요"
    return {
        "verdict": verdict,
        "message": message,
        "before": before,
        "suggestions": suggestions,
        "timed_out": search.expired(),
    }
