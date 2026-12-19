"""즉시 판정: 방 좌표계(canonical) 배치에서 어떤 기준을 어디서 어겼는지 찾는다.

입력은 build_layout_problem()이 만든 problem이고, 좌표는 방 왼쪽 아래 모서리가
(0, 0)인 미터 단위 평면 좌표다. 영역(region)도 같은 좌표로 돌려주며, 앱 좌표로의
변환은 server/fit/frames.py가 맡는다.

판정 계산은 채점·최적화와 같은 함수(workers/optimizer)를 써서 결과가 서로 어긋나지 않게 한다.

실제 스캔에는 오차가 있어 두 가지를 더 맞춘다.
- RoomPlan은 L자 책상 하나를 테이블 여러 조각으로 나눠 인식한다. 허용 오차(3cm) 안으로
  맞닿은 테이블 조각은 한 책상으로 보고, 그 책상의 의자는 어느 조각 아래로 들어가도 된다.
- 사용 공간도 겹침과 같은 허용 오차를 둔다: 옆으로 3cm 안쪽으로 걸친 가구는 막지 않는다.
앱이 가구 종류(usage)를 보낸 가구는 종류별 기준(furniture_rules.py)으로, 나머지는 역할별 기준으로 본다.

사용 공간은 면을 5cm 폭으로 잘라 조각마다 트인 깊이를 잰다. 일부만 막혀 기준 깊이만큼의
폭이 트여 있으면 쓸 수는 있으니 주의로 본다.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from server.fit import criteria as C
from server.fit.furniture_rules import KIND_NAMES, need_for
from workers.optimizer import lh_principles as lh
from workers.optimizer.layout import CanonicalLayoutOptimizer
from workers.optimizer.scoring import (
    CHAIR_TUCK_RATIO,
    PROBE_STEP_M,
    USE_CLEARANCE,
    _coords,
    _footprints,
    _protrusion,
    overlapping_pair_list,
)

Polygon = list[list[float]]

_CODE_PRIORITY = {"collision": 0, "out_of_room": 1, "door_swing": 2}
_TABLE_TYPES = {"table", "desk"}
_ROLE_NAMES = {"desk": "책상", "wardrobe": "옷장", "low_storage": "수납장", "single_bed": "침대"}


def _clip(subject: np.ndarray, clip: np.ndarray) -> Polygon:
    """Intersection of two convex polygons (Sutherland–Hodgman)."""
    output = [tuple(p) for p in np.asarray(subject, dtype=float)]
    clip = np.asarray(clip, dtype=float)
    # Clip polygon must be counter-clockwise for the inside test below.
    area = sum(clip[i - 1][0] * clip[i][1] - clip[i][0] * clip[i - 1][1] for i in range(len(clip)))
    if area < 0:
        clip = clip[::-1]
    for k in range(len(clip)):
        a, b = clip[k - 1], clip[k]
        inputs, output = output, []
        if not inputs:
            break

        def inside(p) -> bool:
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def cross_point(p, q):
            x1, y1, x2, y2 = a[0], a[1], b[0], b[1]
            x3, y3, x4, y4 = p[0], p[1], q[0], q[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-12:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

        prev = inputs[-1]
        for cur in inputs:
            if inside(cur):
                if not inside(prev):
                    output.append(cross_point(prev, cur))
                output.append(cur)
            elif inside(prev):
                output.append(cross_point(prev, cur))
            prev = cur
    return _poly(output)


def _poly(points) -> Polygon:
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in points]


def _rule(criterion: C.Criterion) -> dict[str, Any]:
    return asdict(criterion)


def _issue(criterion, level, message, detail, items, region) -> dict[str, Any]:
    return {
        "code": criterion.code,
        "level": level,
        "message": message,
        "detail": detail,
        "items": items,
        "region": region,
        "rule": _rule(criterion),
    }


def _name(item: dict[str, Any], role: str) -> str:
    if item.get("usage"):
        return KIND_NAMES[item["usage"]["kind"]]
    return _ROLE_NAMES.get(role) or C.TYPE_NAMES.get(item.get("type", ""), "가구")


def _required_strip(center: np.ndarray, footprint: np.ndarray, direction: np.ndarray, depth: float) -> Polygon:
    """The floor strip in front of the face toward `direction` that the piece needs to be used."""
    lateral = np.array([-direction[1], direction[0]])
    offsets = footprint - center
    reach = float((offsets @ direction).max())
    half = float(np.abs(offsets @ lateral).max())
    near = center + direction * reach
    far = center + direction * (reach + depth)
    return _poly([near - lateral * half, near + lateral * half, far + lateral * half, far - lateral * half])


def _area(poly) -> float:
    pts = np.asarray(poly, dtype=float)
    if len(pts) < 3:
        return 0.0
    return 0.5 * abs(float(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))))


def _grow(footprint: np.ndarray, margin: float) -> np.ndarray:
    """The rectangle `footprint` pushed outward by `margin` on every side."""
    fp = np.asarray(footprint, dtype=float)
    u = fp[1] - fp[0]
    v = fp[2] - fp[1]
    u, v = u / max(np.linalg.norm(u), 1e-12), v / max(np.linalg.norm(v), 1e-12)
    center = fp.mean(axis=0)
    return np.array([p + margin * (np.sign((p - center) @ u) * u + np.sign((p - center) @ v) * v) for p in fp])


def _table_groups(optimizer, footprints) -> list[int]:
    """Group id per piece: table pieces touching within the tolerance share one id (one desk)."""
    items = optimizer.furnitures
    parent = list(range(len(items)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    tables = [k for k, f in enumerate(items) if f.get("type") in _TABLE_TYPES]
    for a_pos, a in enumerate(tables):
        for b in tables[a_pos + 1:]:
            if optimizer._vertically_apart(a, b):
                continue
            # 3cm 넘게 겹치면 충돌이지 한 책상이 아니다.
            if CanonicalLayoutOptimizer._sat_penetration(footprints[a], footprints[b]) > C.TOLERANCE_M:
                continue
            if CanonicalLayoutOptimizer._sat_penetration(_grow(footprints[a], C.TOLERANCE_M), footprints[b]) > 1e-6:
                parent[find(a)] = find(b)
    return [find(k) for k in range(len(items))]


def _chair_supports(optimizer, groups: list[int]) -> dict[int, set[int]]:
    """For each chair paired to a desk/table: every piece of that desk."""
    items = optimizer.furnitures
    by_id = {f["id"]: k for k, f in enumerate(items)}
    supports: dict[int, set[int]] = {}
    for c, f in enumerate(items):
        k = by_id.get(f.get("pair_with")) if f.get("type") == "chair" else None
        if k is not None:
            supports[c] = {m for m in range(len(items)) if groups[m] == groups[k]}
    return supports


def _related(optimizer, i: int, j: int, groups, supports, by_id) -> bool:
    """Pieces that are meant to sit together: a chair and its desk, or two pieces of one desk."""
    if optimizer._is_paired_relationship(i, j, by_id):
        return True
    if groups[i] == groups[j] and optimizer.furnitures[i].get("type") in _TABLE_TYPES:
        return True
    return j in supports.get(i, ()) or i in supports.get(j, ())


def _collisions(optimizer, coords, footprints, supports) -> list[tuple[int, int]]:
    """overlapping_pair_list, plus the chair allowance under every piece of its desk."""
    items = optimizer.furnitures
    kept = []
    for i, j in overlapping_pair_list(optimizer, coords, footprints):
        chair, support = (i, j) if items[i].get("type") == "chair" else (j, i)
        if items[chair].get("type") == "chair" and support in supports.get(chair, ()):
            depth = CanonicalLayoutOptimizer._sat_penetration(footprints[chair], footprints[support]) - max(
                optimizer._allowed_chair_support_penetration(
                    items[chair], coords[chair], items[support], coords[support]
                ),
                CHAIR_TUCK_RATIO * float(items[chair]["extent"][1]),
            )
            if depth <= C.TOLERANCE_M:
                continue
        kept.append((i, j))
    return kept


def _room_limit(optimizer, points, direction: np.ndarray) -> float:
    """How far the points can move along `direction` before leaving the room rectangle."""
    limit = math.inf
    for p in points:
        for axis, size in ((0, optimizer.room_width), (1, optimizer.room_depth)):
            if p[axis] < -C.TOLERANCE_M or p[axis] > size + C.TOLERANCE_M:
                return 0.0
            if direction[axis] > 1e-9:
                limit = min(limit, (size - p[axis]) / direction[axis])
            elif direction[axis] < -1e-9:
                limit = min(limit, -p[axis] / direction[axis])
    return max(0.0, limit)


def _face_profile(optimizer, i, coords, footprints, direction, needed, related, exact=False):
    """Free depth (up to `needed`) of each 5cm slice of the face toward `direction`.

    Depths are in 5cm steps like the score, or unrounded with `exact`.

    The face is narrowed by the tolerance at both ends, so a neighbour overlapping
    it sideways by scan noise does not block it. Returns (depths, slice width, blockers).
    """
    center = coords[i, :2]
    lateral = np.array([-direction[1], direction[0]])
    offsets = footprints[i] - center
    reach = float((offsets @ direction).max())
    half = max(float(np.abs(offsets @ lateral).max()) - C.TOLERANCE_M, PROBE_STEP_M / 2.0)
    near = center + direction * reach

    def strip(a: float, b: float) -> np.ndarray:
        return np.array([
            near + lateral * a, near + lateral * b,
            near + lateral * b + direction * needed, near + lateral * a + direction * needed,
        ])

    blockers = [
        j for j, other in enumerate(footprints)
        if j != i
        and not optimizer._is_wall_mounted(j)
        and not optimizer._vertically_apart(i, j)
        and not related(i, j)
        and CanonicalLayoutOptimizer._sat_penetration(strip(-half, half), other) > 1e-3
    ]
    count = max(1, math.ceil(2.0 * half / PROBE_STEP_M - 1e-9))
    edges = np.linspace(-half, half, count + 1)
    depths = []
    for a, b in zip(edges[:-1], edges[1:]):
        depth = min(needed, _room_limit(optimizer, [near + lateral * a, near + lateral * b], direction))
        piece = strip(a, b)
        for j in blockers:
            hit = _clip(footprints[j], piece)
            if _area(hit) > 1e-6:
                depth = min(depth, max(0.0, min((np.asarray(q) - near) @ direction for q in hit)))
        # 채점(_free_depth)과 같은 5cm 단위로 잰다.
        depths.append(depth if exact else math.floor(depth / PROBE_STEP_M + 1e-6) * PROBE_STEP_M)
    return depths, 2.0 * half / count, blockers


def _clear_width(depths: list[float], slice_width: float, needed: float) -> float:
    """Widest run of neighbouring slices that are free to the full depth."""
    best = run = 0
    for d in depths:
        run = run + 1 if d >= needed - 1e-9 else 0
        best = max(best, run)
    return best * slice_width


@dataclass
class _Scene:
    """One layout prepared for judging: geometry, roles and which pieces belong together."""

    optimizer: CanonicalLayoutOptimizer
    coords: np.ndarray
    footprints: list[np.ndarray]
    roles: list[str]
    names: list[str]
    ids: list[str]
    supports: dict[int, set[int]]
    related: Callable[[int, int], bool] = field(repr=False)

    @property
    def items(self) -> list[dict[str, Any]]:
        return self.optimizer.furnitures


def _scene(problem: dict[str, Any]) -> _Scene:
    optimizer = CanonicalLayoutOptimizer(problem)
    return _scene_at(optimizer, _coords(optimizer))


def _scene_at(optimizer: CanonicalLayoutOptimizer, coords: np.ndarray) -> _Scene:
    """The same room with the pieces at `coords` (rows of x, y, height, theta)."""
    items = optimizer.furnitures
    footprints = _footprints(optimizer, coords)
    roles = [lh.role(f, items) for f in items]
    by_id = {f["id"]: k for k, f in enumerate(items)}
    groups = _table_groups(optimizer, footprints)
    supports = _chair_supports(optimizer, groups)
    return _Scene(
        optimizer=optimizer,
        coords=coords,
        footprints=footprints,
        roles=roles,
        names=[_name(f, r) for f, r in zip(items, roles)],
        ids=[str(f["id"]) for f in items],
        supports=supports,
        related=lambda i, j: _related(optimizer, i, j, groups, supports, by_id),
    )


@dataclass(frozen=True)
class _UseRule:
    """The space a piece needs: by its role, or by the kind and sizes the app sent."""

    side: str                # furniture_rules.Action.side와 같은 값
    needed: float
    label: str
    criterion: C.Criterion
    tight: str               # 좁을 때 문장
    blocked: str             # 쓸 수 없을 때 문장
    opens: float = 0.0       # 서랍·문이 실제로 나오는 깊이
    slack: float = 0.0       # 필요한 깊이에 두는 허용 오차
    exact: bool = False      # 5cm 단위로 내리지 않고 잰다


def use_rule(scene: _Scene, i: int) -> _UseRule | None:
    if scene.optimizer._is_wall_mounted(i):
        return None
    usage = scene.items[i].get("usage")
    if usage:
        need = need_for(usage)
        if need is None:
            return None
        action = need.action
        return _UseRule(
            side=action.side, needed=need.depth, label=action.label,
            criterion=C.action_criterion(action, need), tight=action.short, blocked=action.blocked or action.short,
            opens=need.opens or 0.0, slack=C.TOLERANCE_M, exact=True,
        )
    rule = USE_CLEARANCE.get(scene.roles[i])
    if rule is None:
        return None
    side, needed, label = rule
    criterion, tight, blocked = C.USE_SPACE[scene.roles[i]]
    # 종류를 모르는 가구는 상자 모양이라 앞뒤가 바뀌어 보일 수 있어, 채점과 같이 앞뒤 중 나은 쪽을 본다.
    side = "front_or_back" if side == "front" else side
    return _UseRule(side, needed, label, criterion, tight, blocked)


def use_directions(scene: _Scene, i: int, rule: _UseRule) -> list[np.ndarray]:
    """Directions the piece may be used from. One with enough space is enough."""
    front = scene.optimizer._world_front(scene.items[i], float(scene.coords[i, 3]))
    if rule.side == "front":
        return [front]
    if rule.side == "front_or_back":
        return [front, -front]
    lateral = np.array([-front[1], front[0]])
    return [lateral, -lateral]


@dataclass
class _UseSpace:
    """How much of the space piece `index` needs to be used is free, on the best side it can be used from."""

    index: int
    rule: _UseRule
    got: float          # 면 전체가 트인 깊이
    clear: float        # 기준 깊이까지 이어서 트인 폭
    blockers: list[int]
    zone: Polygon       # 필요한 바닥 영역 (방 좌표)

    @property
    def level(self) -> str:
        rule = self.rule
        if self.got < rule.opens - rule.slack - 1e-9:
            return C.FAIL  # 서랍·문이 끝까지 나올 자리가 없다.
        if self.got >= rule.needed - rule.slack - 1e-9:
            return C.OK
        if self.clear >= rule.needed - 1e-9:
            return C.CAUTION  # 면 일부만 막혀 기준 깊이만큼의 폭이 트여 있으면 쓸 수는 있다.
        return C.FAIL if self.got <= rule.slack + 1e-9 else C.CAUTION

    @property
    def message(self) -> str:
        return self.rule.blocked if self.level == C.FAIL else self.rule.tight

    @property
    def detail(self) -> str:
        label, needed = self.rule.label, self.rule.needed
        limit = f"기준 {round(needed * 100)}cm" + (", 제품 치수를 몰라 대표값" if self.rule.criterion.estimated else "")
        if self.got < needed - 1e-9 and self.clear >= needed - 1e-9:
            return f"{label} 공간 일부가 막혔어요 (트인 폭 {round(self.clear * 100)}cm, {limit})"
        return f"{label} 공간 {round(self.got * 100)}cm ({limit})"


def _use_space(scene: _Scene, i: int) -> _UseSpace | None:
    rule = use_rule(scene, i)
    if rule is None:
        return None
    needed = rule.needed
    best = None
    for d in use_directions(scene, i, rule):
        depths, width, blockers = _face_profile(
            scene.optimizer, i, scene.coords, scene.footprints, d, needed, scene.related, rule.exact
        )
        got, clear = min(depths), _clear_width(depths, width, needed - rule.slack)
        key = (got >= needed - rule.slack - 1e-9, clear >= needed - 1e-9, got, clear)
        if best is None or key > best[0]:
            best = (key, d, got, clear, blockers)
    _, direction, got, clear, blockers = best
    return _UseSpace(
        index=i,
        rule=rule,
        got=got,
        clear=clear,
        blockers=blockers,
        zone=_required_strip(scene.coords[i, :2], scene.footprints[i], direction, needed),
    )


def _doors(scene: _Scene) -> list[tuple[dict[str, Any], np.ndarray]]:
    optimizer = scene.optimizer
    return [
        (e, optimizer._door_clearance_polygon(e))
        for e in optimizer.fixed_elements
        if e.get("type") == "door" and e.get("wall") in lh.ABSOLUTE_WALLS
    ]


def judge_problem(problem: dict[str, Any], focus_id: str | None = None) -> dict[str, Any]:
    """Return the overall level, the one message to show, and every issue found.

    With `focus_id` (the piece being placed), the overall level and message come
    from issues that involve that piece; problems elsewhere in the room are still
    listed but do not turn the new piece red.
    """
    return _judge(_scene(problem), focus_id)


def _judge(scene: _Scene, focus_id: str | None) -> dict[str, Any]:
    optimizer, footprints, names, ids = scene.optimizer, scene.footprints, scene.names, scene.ids
    issues: list[dict[str, Any]] = []

    # 1. 충돌: 가구끼리 겹침
    for i, j in _collisions(optimizer, scene.coords, footprints, scene.supports):
        message = f"{C.josa(names[j], '과/와')} 겹쳐요" if focus_id == ids[i] else f"{C.josa(names[i], '과/와')} 겹쳐요"
        if focus_id not in (ids[i], ids[j]):
            message = f"{C.josa(names[i], '과/와')} {C.josa(names[j], '이/가')} 겹쳐요"
        issues.append(_issue(
            C.COLLISION, C.FAIL, message, f"{names[i]} ↔ {names[j]}",
            [ids[i], ids[j]], _clip(footprints[i], footprints[j]),
        ))

    # 2. 벽 밖으로 나감
    for i, corners in enumerate(footprints):
        out = _protrusion(optimizer, corners)
        if out > C.TOLERANCE_M:
            issues.append(_issue(
                C.OUT_OF_ROOM, C.FAIL, f"{C.josa(names[i], '이/가')} 벽 밖으로 나가요", f"{round(out * 100)}cm 벗어남",
                [ids[i]], _poly(corners),
            ))

    # 3. 문 회전 영역
    for door, zone in _doors(scene):
        for i, fp in enumerate(footprints):
            if optimizer._is_wall_mounted(i):
                continue
            if CanonicalLayoutOptimizer._sat_penetration(zone, fp) > C.TOLERANCE_M:
                issues.append(_issue(
                    C.DOOR_SWING, C.FAIL, "문이 끝까지 열리지 않아요", f"{C.josa(names[i], '이/가')} 문 열리는 자리에 있어요",
                    [ids[i], str(door.get("id", "door"))], _clip(fp, zone),
                ))

    # 4. 사용 공간: 가구를 쓰는 데 필요한 앞·옆 공간
    for i in range(len(scene.items)):
        use = _use_space(scene, i)
        if use is None or use.level == C.OK:
            continue
        issues.append(_issue(
            use.rule.criterion, use.level, use.message, use.detail,
            [ids[i], *(ids[j] for j in use.blockers)], use.zone,
        ))

    for issue in issues:
        issue["involves_focus"] = focus_id is not None and focus_id in issue["items"]
    issues.sort(key=lambda it: (
        not it["involves_focus"],
        C.LEVEL_ORDER[it["level"]],
        _CODE_PRIORITY.get(it["code"], 3),
    ))
    relevant = [it for it in issues if it["involves_focus"]] if focus_id is not None else issues
    level = min((it["level"] for it in relevant), key=C.LEVEL_ORDER.__getitem__, default=C.OK)
    message = relevant[0]["message"] if relevant else C.OK_MESSAGE
    return {"level": level, "message": message, "issues": issues}


def zones_problem(problem: dict[str, Any]) -> dict[str, Any]:
    """Floor areas to draw in VR: each piece's use space, each door's swing, and the issues.

    Every piece with a use-space rule gets its zone, whether or not it is free,
    with the same level the judge gives it, so VR can colour it directly.
    """
    scene = _scene(problem)
    items = []
    for i in range(len(scene.items)):
        use = _use_space(scene, i)
        if use is None:
            continue
        items.append({
            "identifier": scene.ids[i],
            "name": scene.names[i],
            "level": use.level,
            "rule": _rule(use.rule.criterion),
            "free_m": round(use.got, 2),
            "clear_width_m": round(use.clear, 2),
            "blocked_by": [scene.ids[j] for j in use.blockers],
            "use_zone": use.zone,
        })
    doors = [
        {"identifier": str(door.get("id", "door")), "swing_zone": _poly(zone), "rule": _rule(C.DOOR_SWING)}
        for door, zone in _doors(scene)
    ]
    judged = _judge(scene, None)
    return {"level": judged["level"], "message": judged["message"], "items": items, "doors": doors, "issues": judged["issues"]}
