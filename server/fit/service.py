"""즉시 판정: 저장된 버전을 불러와 앱이 보낸 변경을 덮어쓰고 판정한다.

가구를 끌 때마다 호출되므로, S3에서 읽는 버전 배치와 원본 스캔은 버전별로 메모리에 담아 두고
요청마다 복사본에만 변경을 적용한다(버전 JSON은 저장 후 바뀌지 않는다).
"""
from __future__ import annotations

import copy
import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from server.api.v1.endpoints.rooms_edit import (
    _load_json_from_s3_uri,
    _patch_objects,
    _roomplan_rotation_from_transform,
    _unity_layout_uri,
    _unity_rotation_from_transform,
)
from server.fit.furniture_rules import missing_inputs
from server.fit.frames import IOS, UNITY, Frames, build_frames
from server.fit.judge import judge_problem, zones_problem
from server.fit.suggest import suggest_problem
from server.services.layout_scoring import room_frame
from server.services.transform import build_layout_problem, convert_roomplan_to_optimizer_payload
from server.services.transform.unity_roomplan import (
    denormalize_roomplan_from_unity,
    fix_unity_transforms_from_rotation,
    normalize_roomplan_for_ios_view,
)
from shared.models.room import Room
from shared.models.version import Version

logger = logging.getLogger(__name__)

CACHE_SIZE = 32


@dataclass
class BaseLayouts:
    ios: dict[str, Any]
    frame: dict[str, Any]
    frames: Frames
    unity: dict[str, Any] | None = None


_cache: OrderedDict[int, BaseLayouts] = OrderedDict()
_lock = threading.Lock()


def _cached(version_id: int) -> BaseLayouts | None:
    with _lock:
        base = _cache.get(version_id)
        if base is not None:
            _cache.move_to_end(version_id)
        return base


def _remember(version_id: int, base: BaseLayouts) -> None:
    with _lock:
        _cache[version_id] = base
        _cache.move_to_end(version_id)
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def owned_version(db: Session, user_id: int, room_id: int, version_id: int) -> Version:
    room = db.query(Room).filter(Room.id == room_id, Room.user_id == user_id).first()
    if room is None:
        raise HTTPException(status_code=404, detail="방을 찾을 수 없어요.")
    version = db.query(Version).filter(Version.id == version_id, Version.room_id == room_id).first()
    if version is None:
        raise HTTPException(status_code=404, detail="배치 버전을 찾을 수 없어요.")
    return version


async def load_base(db: Session, version: Version, need_unity: bool) -> BaseLayouts:
    base = _cached(version.id)
    if base is None:
        ios = normalize_roomplan_for_ios_view(await _load_json_from_s3_uri(version.s3_json_url, "iOS"))
        frame = await room_frame(db, version.room_id, _load_json_from_s3_uri)
        if frame is None:
            raise HTTPException(status_code=409, detail="방의 원본 스캔을 불러올 수 없어요.")
        base = BaseLayouts(ios=ios, frame=frame, frames=build_frames(ios, frame))
    if need_unity and base.unity is None:
        base.unity = await _load_json_from_s3_uri(_unity_layout_uri(version), "Unity")
    _remember(version.id, base)
    return base


def _apply_changes(base: BaseLayouts, ios_objects: list[dict] | None, objects: list[dict] | None) -> dict[str, Any]:
    """앱이 보낸 변경을 적용한 iOS 좌표 배치 (rooms_edit.build_edited_layouts와 같은 변환)."""
    return _apply_changes_with_app_objects(base, ios_objects, objects)[0]


def _apply_changes_with_app_objects(
    base: BaseLayouts, ios_objects: list[dict] | None, objects: list[dict] | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(iOS 좌표 배치, 요청과 같은 좌표계의 가구 목록)."""
    if objects:
        unity = _patch_objects(copy.deepcopy(base.unity), copy.deepcopy(objects), "Unity", "unity")
        app_objects = copy.deepcopy(unity.get("objects", []))
        layout = normalize_roomplan_for_ios_view(
            denormalize_roomplan_from_unity(fix_unity_transforms_from_rotation(unity))
        )
        return layout, app_objects
    if ios_objects:
        layout = normalize_roomplan_for_ios_view(
            _patch_objects(copy.deepcopy(base.ios), copy.deepcopy(ios_objects), "iOS", "roomplan")
        )
        return layout, layout.get("objects", [])
    return base.ios, base.ios.get("objects", [])


def _usages(layout: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(o.get("identifier")): o["usage"] for o in layout.get("objects", []) if o.get("usage")}


def _problem(base: BaseLayouts, layout: dict[str, Any], focus_identifier: str | None = None) -> dict[str, Any]:
    problem = build_layout_problem(convert_roomplan_to_optimizer_payload(layout, frame_src=base.frame))
    # 가구 종류와 제품 치수는 판정에만 쓰고, 최적화 입력에는 넣지 않는다.
    usages = _usages(layout)
    for item in problem["movable_items"]:
        if str(item["id"]) in usages:
            item["usage"] = usages[str(item["id"])]
    known = {str(item["id"]) for item in problem["movable_items"]}
    if focus_identifier is not None and focus_identifier not in known:
        raise HTTPException(status_code=400, detail=f"focus_identifier={focus_identifier} 가구가 배치에 없어요.")
    return problem


def _to_space(result: dict[str, Any], frames: Frames, space: str) -> dict[str, Any]:
    for issue in result["issues"]:
        issue["region"] = frames.convert(issue["region"], space)
    return result


def check_layout(
    base: BaseLayouts,
    ios_objects: list[dict] | None,
    objects: list[dict] | None,
    focus_identifier: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    space = UNITY if objects else IOS
    layout = _apply_changes(base, ios_objects, objects)
    problem = _problem(base, layout, focus_identifier)
    result = _to_space(judge_problem(problem, focus_identifier), base.frames, space)
    result["missing"] = [
        {"identifier": identifier, "field": field, "message": message}
        for identifier, usage in _usages(layout).items()
        if focus_identifier in (None, identifier)
        for field, message in missing_inputs(usage)
    ]
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    result["coordinate_space"] = space
    result["elapsed_ms"] = elapsed_ms
    logger.info(
        "fit.check level=%s issues=%d focus=%s elapsed_ms=%.1f",
        result["level"], len(result["issues"]), focus_identifier, elapsed_ms,
    )
    return result


def zones_layout(base: BaseLayouts, space: str) -> dict[str, Any]:
    """저장된 배치에서 VR이 바닥에 그릴 영역: 가구별 사용 공간, 문 열리는 영역, 문제 영역."""
    started = time.perf_counter()
    result = zones_problem(_problem(base, base.ios))
    for item in result["items"]:
        item["use_zone"] = base.frames.convert(item["use_zone"], space)
    for door in result["doors"]:
        door["swing_zone"] = base.frames.convert(door["swing_zone"], space)
    for issue in result["issues"]:
        issue["region"] = base.frames.convert(issue["region"], space)
        issue["involves_focus"] = False
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    result["coordinate_space"] = space
    result["elapsed_ms"] = elapsed_ms
    logger.info(
        "fit.zones items=%d doors=%d issues=%d elapsed_ms=%.1f",
        len(result["items"]), len(result["doors"]), len(result["issues"]), elapsed_ms,
    )
    return result


def _offset_in(frames: Frames, offset: list[float], space: str) -> tuple[float, float]:
    """A floor offset in room coordinates → the same offset in the app's frame."""
    if space == UNITY:
        return offset[0], offset[1]
    c, s = math.cos(frames.theta), math.sin(frames.theta)
    return offset[0] * c - offset[1] * s, offset[0] * s + offset[1] * c


def _app_yaw(source: dict[str, Any], space: str) -> float:
    rotation = source.get("rotation")
    if isinstance(rotation, list) and rotation:
        return float(rotation[1] if len(rotation) >= 3 else rotation[0])
    transform = source.get("transform")
    if transform:
        rotate = _unity_rotation_from_transform if space == UNITY else _roomplan_rotation_from_transform
        return rotate(transform)[1]
    return 0.0


def _place_in(frames: Frames, source: dict[str, Any], offset: list[float], turn_deg: int, space: str) -> dict[str, Any]:
    """New center and rotation in the app's frame. A turn in room coordinates is the same turn
    in iOS yaw and the opposite turn in Unity yaw (Unity's z axis is flipped)."""
    dx, dz = _offset_in(frames, offset, space)
    center = [float(v) for v in source["center"]]
    turn = math.radians(turn_deg) * (-1.0 if space == UNITY else 1.0)
    yaw = math.atan2(math.sin(_app_yaw(source, space) + turn), math.cos(_app_yaw(source, space) + turn))
    return {
        "center": [round(center[0] + dx, 4), round(center[1], 4), round(center[2] + dz, 4)],
        "rotation": [0.0, round(yaw, 6), 0.0],
        "offset": [round(dx, 3), round(dz, 3)],
    }


def suggest_layout(
    base: BaseLayouts,
    ios_objects: list[dict] | None,
    objects: list[dict] | None,
    focus_identifier: str,
) -> dict[str, Any]:
    """새 가구가 들어가도록 다른 가구를 가장 적게 옮기는 안. 배치는 저장하지 않는다."""
    started = time.perf_counter()
    space = UNITY if objects else IOS
    layout, app_objects = _apply_changes_with_app_objects(base, ios_objects, objects)
    problem = _problem(base, layout, focus_identifier)
    result = suggest_problem(problem, focus_identifier)

    by_id = {str(o.get("identifier")): o for o in app_objects}
    for suggestion in result["suggestions"]:
        _to_space(suggestion["after"], base.frames, space)
        for move in suggestion["moves"]:
            source = by_id[move["identifier"]]
            dx, dz = _offset_in(base.frames, move.pop("offset"), space)
            move.pop("index")
            center = [float(v) for v in source["center"]]
            move["center"] = [round(center[0] + dx, 4), round(center[1], 4), round(center[2] + dz, 4)]
            move["rotation"] = source.get("rotation")
            move["offset"] = [round(dx, 3), round(dz, 3)]
    focus_source = by_id[focus_identifier]
    for place in result["places"]:
        _to_space(place["after"], base.frames, space)
        place.update(_place_in(base.frames, focus_source, place["offset"], place["turn_deg"], space))
    result["before"] = _to_space(result["before"], base.frames, space)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    result["coordinate_space"] = space
    result["elapsed_ms"] = elapsed_ms
    logger.info(
        "fit.suggest verdict=%s suggestions=%d places=%d focus=%s timed_out=%s elapsed_ms=%.1f",
        result["verdict"], len(result["suggestions"]), len(result["places"]), focus_identifier,
        result["timed_out"], elapsed_ms,
    )
    return result
