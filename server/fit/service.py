"""즉시 판정: 저장된 버전을 불러와 앱이 보낸 변경을 덮어쓰고 판정한다.

가구를 끌 때마다 호출되므로, S3에서 읽는 버전 배치와 원본 스캔은 버전별로 메모리에 담아 두고
요청마다 복사본에만 변경을 적용한다(버전 JSON은 저장 후 바뀌지 않는다).
"""
from __future__ import annotations

import copy
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from server.api.v1.endpoints.rooms_edit import _load_json_from_s3_uri, _patch_objects, _unity_layout_uri
from server.fit.frames import IOS, UNITY, Frames, build_frames
from server.fit.judge import judge_problem, zones_problem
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
    if objects:
        unity = _patch_objects(copy.deepcopy(base.unity), copy.deepcopy(objects), "Unity", "unity")
        return normalize_roomplan_for_ios_view(denormalize_roomplan_from_unity(fix_unity_transforms_from_rotation(unity)))
    if ios_objects:
        return normalize_roomplan_for_ios_view(
            _patch_objects(copy.deepcopy(base.ios), copy.deepcopy(ios_objects), "iOS", "roomplan")
        )
    return base.ios


def check_layout(
    base: BaseLayouts,
    ios_objects: list[dict] | None,
    objects: list[dict] | None,
    focus_identifier: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    space = UNITY if objects else IOS
    layout = _apply_changes(base, ios_objects, objects)
    problem = build_layout_problem(convert_roomplan_to_optimizer_payload(layout, frame_src=base.frame))
    known = {str(item["id"]) for item in problem["movable_items"]}
    if focus_identifier is not None and focus_identifier not in known:
        raise HTTPException(status_code=400, detail=f"focus_identifier={focus_identifier} 가구가 배치에 없어요.")

    result = judge_problem(problem, focus_identifier)
    for issue in result["issues"]:
        issue["region"] = base.frames.convert(issue["region"], space)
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
    problem = build_layout_problem(convert_roomplan_to_optimizer_payload(base.ios, frame_src=base.frame))
    result = zones_problem(problem)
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
