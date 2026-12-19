"""공간 편집 — USER_EDITED 버전 생성/이름 수정/삭제"""
from __future__ import annotations

import logging
import math
import re

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func

from server.api.v1.deps import get_current_user
from server.api.v1.endpoints.rooms_common import _scan_root, _user_s3_segment
from server.core.s3 import (
    delete_objects,
    get_json,
    list_keys,
    parse_s3_uri,
    upload_json,
)
from server.schemas.room_view import (
    UserEditedVersionCreateRequest,
    UserEditedVersionCreateResponse,
    UserEditedVersionRenameRequest,
    UserEditedVersionRenameResponse,
)
from server.fit.furniture_rules import parse_usage
from server.services.display_colors import ensure_display_colors
from server.services.transform.unity_roomplan import (
    denormalize_roomplan_from_unity,
    fix_unity_transforms_from_rotation,
    normalize_roomplan_for_ios_view,
    normalize_roomplan_for_unity,
)
from shared.db import SessionLocal
from shared.models.room import Room
from shared.models.user import User
from shared.models.version import Version

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_VERSION_COUNT = 5
DISPLAY_NAME_MAX_LENGTH = 30
CREATE_OPERATION = "create"
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
PATCHABLE_OBJECT_FIELDS = {
    "center",
    "rotation",
    "transform",
    "frontVector",
    "backVector",
    "leftVector",
    "rightVector",
    "upVector",
}


def _round6(value: float) -> float:
    return round(float(value), 6)


def _unity_rotation_from_transform(transform: list[list[float]]) -> list[float]:
    # Catalog GLB furniture faces local -Z in Unity, while RoomPlan transform row 2 is the back axis.
    yaw = math.atan2(float(transform[2][0]), float(transform[2][2]))
    return [0.0, _round6(yaw), 0.0]


def _roomplan_rotation_from_transform(transform: list[list[float]]) -> list[float]:
    yaw = math.atan2(float(transform[0][2]), float(transform[0][0]))
    return [0.0, _round6(yaw), 0.0]


def _yaw_from_rotation(rotation: list) -> float:
    if len(rotation) >= 3:
        return float(rotation[1])
    if len(rotation) >= 1:
        return float(rotation[0])
    raise HTTPException(status_code=400, detail="rotation은 [x, y, z] 또는 [yaw] 형식이어야 합니다.")


def _apply_yaw_to_transform(item: dict, yaw: float, coordinate_space: str) -> None:
    transform = item.get("transform")
    if not isinstance(transform, list) or len(transform) < 4:
        center = item.get("center") or [0.0, 0.0, 0.0]
        transform = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [_round6(center[0]), _round6(center[1]), _round6(center[2]), 1.0],
        ]

    c = math.cos(yaw)
    s = math.sin(yaw)
    if coordinate_space == "roomplan":
        transform[0][0:3] = [_round6(c), 0.0, _round6(s)]
        transform[1][0:3] = [0.0, 1.0, 0.0]
        transform[2][0:3] = [_round6(-s), 0.0, _round6(c)]
        item["transform"] = transform
        return

    transform[0][0:3] = [_round6(c), 0.0, _round6(-s)]
    transform[1][0:3] = [0.0, 1.0, 0.0]
    transform[2][0:3] = [_round6(s), 0.0, _round6(c)]
    item["transform"] = transform


def _center_y(item: dict, coordinate_space: str = "unity") -> float:
    """Height to keep when a move only changes x/z.

    Unity payloads are floor-normalized (floor at y=0), so an OBB reaching below
    zero means the object is sunk into the floor and gets lifted back up. RoomPlan
    payloads keep the scanner's own origin, where the floor sits at whatever y the
    device started at — usually negative — so the same lift would push every edited
    object into the air by the floor depth.
    """
    lift_sunk_objects = coordinate_space != "roomplan"

    center = item.get("center")
    if isinstance(center, list) and len(center) >= 2:
        center_y = float(center[1])
        obb_min_y = _obb_min_y(item)
        if lift_sunk_objects and obb_min_y is not None and obb_min_y < -0.01:
            return center_y - obb_min_y
        return center_y

    transform = item.get("transform")
    if isinstance(transform, list) and len(transform) >= 4 and len(transform[3]) >= 2:
        center_y = float(transform[3][1])
        obb_min_y = _obb_min_y(item)
        if lift_sunk_objects and obb_min_y is not None and obb_min_y < -0.01:
            return center_y - obb_min_y
        return center_y

    return 0.0


def _obb_min_y(item: dict) -> float | None:
    vertices = item.get("obbVertices")
    if not isinstance(vertices, list):
        return None

    y_values = [
        float(vertex[1])
        for vertex in vertices
        if isinstance(vertex, list) and len(vertex) >= 2 and isinstance(vertex[1], (int, float))
    ]
    if not y_values:
        return None

    return min(y_values)


def _vec3(row: list) -> list[float]:
    return [float(row[0]), float(row[1]), float(row[2])]


def _neg(vector: list[float]) -> list[float]:
    return [_round6(-value) for value in vector]


def _rounded(vector: list[float]) -> list[float]:
    return [_round6(value) for value in vector]


def _rounded_transform(transform: list[list[float]]) -> list[list[float]]:
    rounded = []
    for row in transform:
        rounded.append([_round6(value) if isinstance(value, (int, float)) else value for value in row])
    return rounded


def _translation_norm(values: list[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _normalized_xz_axis(vector: list[float]) -> list[float] | None:
    length = math.sqrt(float(vector[0]) * float(vector[0]) + float(vector[2]) * float(vector[2]))
    if length < 1e-6:
        return None
    return [_round6(float(vector[0]) / length), 0.0, _round6(float(vector[2]) / length)]


def _canonicalize_roomplan_transform(transform: list[list[float]]) -> list[list[float]]:
    back = _normalized_xz_axis(transform[2])
    if back is None:
        return transform

    right = [back[2], 0.0, _round6(-back[0])]
    transform[0][0:3] = right
    transform[1][0:3] = [0.0, 1.0, 0.0]
    transform[2][0:3] = back
    return transform


def _normalize_incoming_transform(transform: list[list[float]], coordinate_space: str) -> list[list[float]]:
    rounded = _rounded_transform(transform)
    if coordinate_space != "roomplan":
        return rounded

    row_translation = rounded[3][0:3]
    column_translation = [rounded[0][3], rounded[1][3], rounded[2][3]]
    if _translation_norm(row_translation) < 1e-6 and _translation_norm(column_translation) > 1e-6:
        rounded = [[rounded[col][row] for col in range(4)] for row in range(4)]

    return _canonicalize_roomplan_transform(rounded)


def _sync_vectors_from_transform(item: dict, coordinate_space: str) -> None:
    transform = item.get("transform")
    if not isinstance(transform, list) or len(transform) < 4:
        return
    if any(not isinstance(transform[row], list) or len(transform[row]) < 3 for row in range(3)):
        return

    right = _vec3(transform[0])
    up = _vec3(transform[1])
    back = _vec3(transform[2])
    item["rightVector"] = _rounded(right)
    item["leftVector"] = _neg(right)
    item["upVector"] = _rounded(up)
    item["backVector"] = _rounded(back)
    item["frontVector"] = _neg(back)
    if coordinate_space == "roomplan":
        item["rotation"] = _roomplan_rotation_from_transform(transform)
    else:
        item["rotation"] = _unity_rotation_from_transform(transform)


def _sync_obb_vertices(item: dict) -> None:
    center = item.get("center")
    dimensions = item.get("dimensions")
    transform = item.get("transform")
    if not (
        isinstance(center, list) and len(center) >= 3
        and isinstance(dimensions, list) and len(dimensions) >= 3
        and isinstance(transform, list) and len(transform) >= 3
    ):
        return
    if any(not isinstance(transform[row], list) or len(transform[row]) < 3 for row in range(3)):
        return

    hx, hy, hz = float(dimensions[0]) / 2.0, float(dimensions[1]) / 2.0, float(dimensions[2]) / 2.0
    center_v = _vec3(center)
    right = _vec3(transform[0])
    up = _vec3(transform[1])
    back = _vec3(transform[2])

    vertices = []
    for sx in (1.0, -1.0):
        for sy in (-1.0, 1.0):
            for sz in (1.0, -1.0):
                point = [
                    center_v[axis] + right[axis] * hx * sx + up[axis] * hy * sy + back[axis] * hz * sz
                    for axis in range(3)
                ]
                vertices.append(_rounded(point))
    item["obbVertices"] = vertices


def _apply_pose_update(target: dict, update: dict, coordinate_space: str) -> None:
    preserved_y = _center_y(target, coordinate_space)
    preserved_rotation = target.get("rotation")
    preserved_yaw = (
        _yaw_from_rotation(preserved_rotation)
        if isinstance(preserved_rotation, list) and preserved_rotation
        else None
    )

    if "center" in update:
        center = update["center"]
        if not isinstance(center, list) or len(center) < 3:
            raise HTTPException(status_code=400, detail="center는 [x, y, z] 형식이어야 합니다.")
        target["center"] = [_round6(center[0]), _round6(preserved_y), _round6(center[2])]

    if "transform" in update:
        transform = update["transform"]
        if (
            not isinstance(transform, list)
            or len(transform) < 4
            or any(not isinstance(row, list) or len(row) < 4 for row in transform[:4])
        ):
            raise HTTPException(status_code=400, detail="transform은 4x4 행렬 형식이어야 합니다.")
        target["transform"] = _normalize_incoming_transform(transform, coordinate_space)
        if "center" not in update:
            target["center"] = [
                _round6(target["transform"][3][0]),
                _round6(preserved_y),
                _round6(target["transform"][3][2]),
            ]

    if "rotation" in update:
        rotation = update["rotation"]
        if not isinstance(rotation, list):
            raise HTTPException(status_code=400, detail="rotation은 배열 형식이어야 합니다.")
        yaw = _yaw_from_rotation(rotation)
        target["rotation"] = [0.0, _round6(yaw), 0.0]
        _apply_yaw_to_transform(target, yaw, coordinate_space)

    if "transform" in update or "center" in update or "rotation" in update:
        transform = target.get("transform")
        if isinstance(transform, list) and len(transform) >= 4:
            transform[3][0:3] = target["center"]
        if "rotation" not in update and "transform" not in update and preserved_yaw is not None:
            target["rotation"] = [0.0, _round6(preserved_yaw), 0.0]
            _apply_yaw_to_transform(target, preserved_yaw, coordinate_space)
        _sync_vectors_from_transform(target, coordinate_space)
        _sync_obb_vertices(target)


def _unity_layout_uri(version: Version) -> str | None:
    if not isinstance(version.json_data, dict):
        json_data = {}
    else:
        json_data = version.json_data

    unity_uri = (
        json_data.get("unity_layout_json")
        or json_data.get("unity_roomplan_optimized_json")
    )
    if unity_uri:
        return unity_uri

    if version.s3_json_url and version.s3_json_url.endswith("/room_data.json"):
        return version.s3_json_url.removesuffix("/room_data.json") + "/room_data.unity.json"

    return None


async def _load_json_from_s3_uri(uri: str | None, label: str) -> dict:
    parsed = parse_s3_uri(uri)
    if parsed is None:
        raise HTTPException(status_code=400, detail=f"{label} JSON 경로가 없습니다.")
    _, key = parsed
    return await get_json(key)


def _display_name(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(status_code=400, detail=f"{label} display_name을 입력해 주세요.")
    name = value.strip()
    if len(name) > DISPLAY_NAME_MAX_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"{label} display_name은 {DISPLAY_NAME_MAX_LENGTH}자까지 쓸 수 있어요.",
        )
    return name


def _set_usage(target: dict, update: dict, label: str) -> None:
    """가구 종류와 제품 치수. null을 보내면 지운다."""
    if "usage" not in update:
        return
    if update["usage"] is None:
        target.pop("usage", None)
        return
    try:
        target["usage"] = parse_usage(update["usage"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{label} {exc}") from exc


def _number_triple(value, field: str, label: str, *, positive: bool = False) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) < 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value[:3])
    ):
        raise HTTPException(status_code=400, detail=f"{label} 새 가구의 {field}는 [x, y, z] 숫자 배열이어야 합니다.")
    if positive and any(float(v) <= 0 for v in value[:3]):
        raise HTTPException(status_code=400, detail=f"{label} 새 가구의 {field}는 0보다 커야 합니다.")
    return [_round6(v) for v in value[:3]]


def _new_object(update: dict, label: str, coordinate_space: str) -> dict:
    """A furniture object the user added on the device, in the same shape as scanned ones."""
    category = update.get("category") or "custom"
    if not isinstance(category, str):
        raise HTTPException(status_code=400, detail=f"{label} 새 가구의 category는 문자열이어야 합니다.")
    rotation = update.get("rotation") or [0.0, 0.0, 0.0]
    if not isinstance(rotation, list):
        raise HTTPException(status_code=400, detail="rotation은 배열 형식이어야 합니다.")
    yaw = _yaw_from_rotation(rotation)

    item = {
        "identifier": update["identifier"],
        "category": category,
        "display_name": _display_name(update.get("display_name"), label),
        "center": _number_triple(update.get("center"), "center", label),
        "dimensions": _number_triple(update.get("dimensions"), "dimensions", label, positive=True),
    }
    color = update.get("color_hex")
    if isinstance(color, str) and _HEX_COLOR.fullmatch(color):
        item["display_color_hex"] = color.upper()
    _set_usage(item, update, label)

    _apply_yaw_to_transform(item, yaw, coordinate_space)
    item["transform"][3][0:3] = item["center"]
    _sync_vectors_from_transform(item, coordinate_space)
    _sync_obb_vertices(item)
    return item


def _patch_objects(base_layout: dict, updates: list[dict], label: str, coordinate_space: str) -> dict:
    if not updates:
        raise HTTPException(status_code=400, detail=f"{label} 수정 object 목록이 비어 있습니다.")

    base_objects = base_layout.get("objects")
    if not isinstance(base_objects, list):
        raise HTTPException(status_code=400, detail=f"{label} JSON에 objects 배열이 없습니다.")

    object_by_identifier = {
        item.get("identifier"): item
        for item in base_objects
        if isinstance(item, dict) and item.get("identifier")
    }

    for update in updates:
        identifier = update.get("identifier")
        if not identifier:
            raise HTTPException(status_code=400, detail=f"{label} 수정 object에 identifier가 필요합니다.")

        operation = update.get("operation")
        if operation == CREATE_OPERATION:
            if identifier in object_by_identifier:
                raise HTTPException(
                    status_code=400,
                    detail=f"{label} JSON에 identifier={identifier} object가 이미 있습니다.",
                )
            item = _new_object(update, label, coordinate_space)
            base_objects.append(item)
            object_by_identifier[identifier] = item
            continue
        if operation not in (None, "update"):
            raise HTTPException(status_code=400, detail=f"{label} 지원하지 않는 operation={operation}입니다.")

        target = object_by_identifier.get(identifier)
        if target is None:
            raise HTTPException(
                status_code=400,
                detail=f"{label} JSON에서 identifier={identifier} object를 찾을 수 없습니다.",
            )

        _apply_pose_update(target, update, coordinate_space)
        if "display_name" in update:
            target["display_name"] = _display_name(update["display_name"], label)
        _set_usage(target, update, label)

    return base_layout


def _version_s3_prefix(version: Version) -> str | None:
    parsed = parse_s3_uri(version.s3_json_url)
    if parsed is None:
        return None

    _, key = parsed
    marker = "/user_edits/"
    if marker not in key:
        return None

    prefix, filename = key.rsplit("/", 1)
    if not filename:
        return None
    return f"{prefix}/"


async def build_edited_layouts(
    parent_version: Version,
    ios_objects: list[dict] | None,
    objects: list[dict] | None,
) -> tuple[dict, dict]:
    """Apply edited furniture poses to a parent version.

    iOS sends `ios_objects` (RoomPlan frame), Unity sends `objects` (Unity frame).
    Returns (iOS RoomPlan layout, Unity layout), each derived from the other when
    only one side was edited.
    """
    ios_layout = await _load_json_from_s3_uri(parent_version.s3_json_url, "iOS")
    ensure_display_colors(ios_layout)

    if ios_objects is not None:
        if ios_objects:
            ios_layout = normalize_roomplan_for_ios_view(
                _patch_objects(ios_layout, ios_objects, "iOS", "roomplan")
            )
        if objects:
            unity_layout = await _load_json_from_s3_uri(_unity_layout_uri(parent_version), "Unity")
            unity_layout = _patch_objects(unity_layout, objects, "Unity", "unity")
            unity_layout = fix_unity_transforms_from_rotation(unity_layout)
        elif ios_objects:
            unity_layout = normalize_roomplan_for_unity(ios_layout)
            unity_layout = fix_unity_transforms_from_rotation(unity_layout)
        else:
            unity_layout = await _load_json_from_s3_uri(_unity_layout_uri(parent_version), "Unity")
    else:
        unity_layout = await _load_json_from_s3_uri(_unity_layout_uri(parent_version), "Unity")
        if objects:
            ensure_display_colors(unity_layout, ios_layout)
            unity_layout = _patch_objects(unity_layout, objects, "Unity", "unity")
            unity_layout = fix_unity_transforms_from_rotation(unity_layout)
            ios_layout = denormalize_roomplan_from_unity(unity_layout)
            ios_layout = normalize_roomplan_for_ios_view(ios_layout)
    ensure_display_colors(ios_layout)
    ensure_display_colors(unity_layout, ios_layout)
    return ios_layout, unity_layout


# ── POST /rooms/{room_id}/versions ───────────────────────────────────────────
# Unity에서 수정한 가구 배치를 room_id 아래 새 USER_EDITED 버전으로 저장

@router.post(
    "/{room_id}/versions",
    response_model=UserEditedVersionCreateResponse,
    status_code=201,
)
async def create_user_edited_version(
    room_id: int,
    payload: UserEditedVersionCreateRequest,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        room = (
            db.query(Room)
            .filter(Room.id == room_id, Room.user_id == current_user.id)
            .with_for_update()
            .first()
        )
        if not room:
            raise HTTPException(status_code=404, detail="방을 찾을 수 없습니다.")

        parent_version = (
            db.query(Version)
            .filter(
                Version.id == payload.parent_version_id,
                Version.room_id == room.id,
            )
            .first()
        )
        if not parent_version:
            raise HTTPException(status_code=404, detail="부모 버전을 찾을 수 없습니다.")

        current_version_count = (
            db.query(func.count(Version.id))
            .filter(Version.room_id == room.id)
            .scalar()
        )
        if current_version_count >= MAX_VERSION_COUNT:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "저장 가능한 버전 개수를 초과했습니다. USER_EDITED 버전을 삭제한 뒤 다시 저장해주세요.",
                    "current_version_count": current_version_count,
                    "max_version_count": MAX_VERSION_COUNT,
                },
            )

        next_version_no = (
            db.query(func.coalesce(func.max(Version.version_no), 0) + 1)
            .filter(Version.room_id == room.id)
            .scalar()
        )
        has_ios_updates = payload.ios_objects is not None and len(payload.ios_objects) > 0
        has_unity_updates = bool(payload.objects)
        if not has_ios_updates and not has_unity_updates:
            raise HTTPException(
                status_code=400,
                detail="objects 또는 ios_objects 중 하나는 필요합니다.",
            )

        version_name = payload.version_name or f"User Edit {next_version_no}"
        ios_layout, unity_layout = await build_edited_layouts(
            parent_version, payload.ios_objects, payload.objects
        )

        owner_segment = _user_s3_segment(room.user)
        edit_prefix = f"{_scan_root(str(room.id), owner_segment)}/user_edits/version_{next_version_no}"

        ios_key = f"{edit_prefix}/layout.roomplan.json"
        unity_key = f"{edit_prefix}/layout.unity.json"
        ios_s3_url = await upload_json(ios_key, ios_layout)
        unity_s3_url = await upload_json(unity_key, unity_layout)

        # 어느 기기에서 편집했는지는 보내온 좌표로 알 수 있다 — iOS 앱은 ios_objects를,
        # Unity(VR)는 objects를 보낸다. 앱이 버전 목록에 출처를 표시하는 데 쓴다.
        version_json_data = {
            **(payload.json_data or {}),
            "source": "ios_edit" if has_ios_updates else "unity_edit",
            "parent_version_id": parent_version.id,
            "layout_json": ios_s3_url,
            "unity_layout_json": unity_s3_url,
        }

        version = Version(
            room_id=room.id,
            parent_version_id=parent_version.id,
            version_type="USER_EDITED",
            status="READY",
            version_no=next_version_no,
            version_name=version_name,
            s3_json_url=ios_s3_url,
            converted_glb_url=parent_version.converted_glb_url,
            json_data=version_json_data,
        )
        db.add(version)

        db.commit()
        db.refresh(version)

        return UserEditedVersionCreateResponse(
            version_id=version.id,
            room_id=room.id,
            parent_version_id=parent_version.id,
            version_type=version.version_type,
            version_no=version.version_no,
            version_name=version.version_name,
            status=version.status,
            created_at=version.created_at,
        )

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to create USER_EDITED version for room_id={room_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()


# ── PATCH /rooms/{room_id}/versions/{version_id} ──────────────────────────────
# 로그인 사용자가 소유한 USER_EDITED 버전의 표시 이름만 변경

@router.patch(
    "/{room_id}/versions/{version_id}",
    response_model=UserEditedVersionRenameResponse,
)
def rename_user_version(
    room_id: int,
    version_id: int,
    payload: UserEditedVersionRenameRequest,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        room = db.query(Room).filter(Room.id == room_id, Room.user_id == current_user.id).first()
        if not room:
            raise HTTPException(status_code=404, detail="방을 찾을 수 없습니다.")

        version = db.query(Version).filter(
            Version.id == version_id,
            Version.room_id == room.id,
        ).first()
        if not version:
            raise HTTPException(status_code=404, detail="버전을 찾을 수 없습니다.")

        if version.version_type != "USER_EDITED":
            raise HTTPException(
                status_code=403,
                detail="USER_EDITED 버전만 이름을 수정할 수 있습니다.",
            )

        version_name = payload.version_name.strip()
        if not version_name:
            raise HTTPException(status_code=400, detail="버전 이름을 입력해주세요.")

        version.version_name = version_name
        db.commit()
        db.refresh(version)

        return UserEditedVersionRenameResponse(
            version_id=version.id,
            room_id=room.id,
            version_name=version.version_name,
        )

    except HTTPException:
        db.rollback()
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to rename version {version_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()


# ── DELETE /rooms/{room_id}/versions/{version_id} ─────────────────────────────
# origin(ORIGINAL) / optimized(OPTIMIZED) 는 삭제 불가
# USER_EDITED 버전만 삭제 가능

@router.delete("/{room_id}/versions/{version_id}", status_code=204)
def delete_user_version(
    room_id: int,
    version_id: int,
    current_user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        room = db.query(Room).filter(Room.id == room_id, Room.user_id == current_user.id).first()
        if not room:
            raise HTTPException(status_code=404, detail="방을 찾을 수 없습니다.")

        version = db.query(Version).filter(
            Version.id == version_id,
            Version.room_id == room.id,
        ).first()

        if not version:
            raise HTTPException(status_code=404, detail="버전을 찾을 수 없습니다.")

        if version.version_type != "USER_EDITED":
            raise HTTPException(
                status_code=403,
                detail="origin 및 optimized 버전은 삭제할 수 없습니다. USER_EDITED 버전만 삭제 가능합니다.",
            )

        s3_prefix = _version_s3_prefix(version)
        if s3_prefix:
            delete_objects(list_keys(s3_prefix))

        db.delete(version)
        db.commit()

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to delete version {version_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()
