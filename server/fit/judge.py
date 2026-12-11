"""즉시 판정: 방 좌표계(canonical) 배치에서 어떤 기준을 어디서 어겼는지 찾는다.

입력은 build_layout_problem()이 만든 problem이고, 좌표는 방 왼쪽 아래 모서리가
(0, 0)인 미터 단위 평면 좌표다. 영역(region)도 같은 좌표로 돌려주며, 앱 좌표로의
변환은 server/fit/frames.py가 맡는다.

판정 계산은 채점·최적화와 같은 함수(workers/optimizer)를 써서 결과가 서로 어긋나지 않게 한다.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from server.fit import criteria as C
from workers.optimizer import lh_principles as lh
from workers.optimizer.layout import CanonicalLayoutOptimizer
from workers.optimizer.scoring import (
    USE_CLEARANCE,
    _coords,
    _footprints,
    _free_depth,
    _protrusion,
    overlapping_pair_list,
)

Polygon = list[list[float]]

_CODE_PRIORITY = {"collision": 0, "out_of_room": 1, "door_swing": 2}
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
    return {"code": criterion.code, "title": criterion.title, "source": criterion.source, "value_m": criterion.value_m}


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


def _blockers(optimizer, index: int, strip: np.ndarray, footprints, ids: list[str]) -> list[int]:
    """Pieces standing in the space `index` needs (the same exclusions as _free_depth)."""
    by_id = {f["id"]: k for k, f in enumerate(optimizer.furnitures)}
    return [
        j for j, other in enumerate(footprints)
        if j != index
        and not optimizer._is_wall_mounted(j)
        and not optimizer._vertically_apart(index, j)
        and not optimizer._is_paired_relationship(index, j, by_id)
        and CanonicalLayoutOptimizer._sat_penetration(strip, other) > 1e-3
    ]


def judge_problem(problem: dict[str, Any], focus_id: str | None = None) -> dict[str, Any]:
    """Return the overall level, the one message to show, and every issue found.

    With `focus_id` (the piece being placed), the overall level and message come
    from issues that involve that piece; problems elsewhere in the room are still
    listed but do not turn the new piece red.
    """
    optimizer = CanonicalLayoutOptimizer(problem)
    items = optimizer.furnitures
    coords = _coords(optimizer)
    footprints = _footprints(optimizer, coords)
    roles = [lh.role(f, items) for f in items]
    names = [_name(f, r) for f, r in zip(items, roles)]
    ids = [str(f["id"]) for f in items]
    issues: list[dict[str, Any]] = []

    # 1. 충돌: 가구끼리 겹침
    for i, j in overlapping_pair_list(optimizer, coords, footprints):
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
    doors = [e for e in optimizer.fixed_elements if e.get("type") == "door" and e.get("wall") in lh.ABSOLUTE_WALLS]
    for door in doors:
        zone = optimizer._door_clearance_polygon(door)
        for i, fp in enumerate(footprints):
            if optimizer._is_wall_mounted(i):
                continue
            if CanonicalLayoutOptimizer._sat_penetration(zone, fp) > C.TOLERANCE_M:
                issues.append(_issue(
                    C.DOOR_SWING, C.FAIL, "문이 끝까지 열리지 않아요", f"{C.josa(names[i], '이/가')} 문 열리는 자리에 있어요",
                    [ids[i], str(door.get("id", "door"))], _clip(fp, zone),
                ))

    # 4. 사용 공간: 가구를 쓰는 데 필요한 앞·옆 공간
    for i, item in enumerate(items):
        rule = USE_CLEARANCE.get(roles[i])
        if rule is None or optimizer._is_wall_mounted(i):
            continue
        side, needed, label = rule
        criterion, tight_message, blocked_message = C.USE_SPACE[roles[i]]
        front = optimizer._world_front(item, float(coords[i, 3]))
        lateral = np.array([-front[1], front[0]])
        # 앞을 쓰는 가구도 상자 모양이라 앞뒤가 바뀌어 보일 수 있어, 채점과 같이 더 나은 쪽을 본다.
        directions = [front, -front] if side == "front" else [lateral, -lateral]
        got, direction = max(
            ((_free_depth(optimizer, i, coords, footprints, d, needed), d) for d in directions),
            key=lambda pair: pair[0],
        )
        if got >= needed - 1e-9:
            continue
        level = C.FAIL if got <= 1e-9 else C.CAUTION
        strip = _required_strip(coords[i, :2], footprints[i], direction, needed)
        issues.append(_issue(
            criterion, level, blocked_message if level == C.FAIL else tight_message,
            f"{label} 공간 {round(got * 100)}cm (기준 {round(needed * 100)}cm)",
            [ids[i], *(ids[j] for j in _blockers(optimizer, i, np.array(strip), footprints, ids))], strip,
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
