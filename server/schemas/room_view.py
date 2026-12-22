from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class RoomSummaryResponse(BaseModel):
    room_id: int
    status: str
    optimization_status: str


class RoomNameUpdateRequest(BaseModel):
    name: str | None = Field(default=None, max_length=100)


class RoomNameUpdateResponse(BaseModel):
    room_id: int
    name: str | None = None


class RoomVersionItem(BaseModel):
    version_id: int
    version_type: str
    version_no: int
    version_name: str | None = None
    # 편집본을 만든 곳: "IOS" | "UNITY". 출처를 남기기 전에 저장된 버전은 None.
    editor: str | None = None
    status: str = "READY"
    created_at: datetime | None = None
    is_latest: bool
    can_delete: bool


class RoomVersionsResponse(BaseModel):
    room_id: int
    current_version_count: int
    max_version_count: int
    can_create_user_version: bool
    remaining_user_edit_slots: int
    versions: list[RoomVersionItem]


class MyRoomListItem(BaseModel):
    room_id: int
    name: str | None = None
    created_at: datetime | None = None
    has_original: bool
    has_optimized: bool
    user_edited_count: int


class MyRoomListResponse(BaseModel):
    rooms: list[MyRoomListItem]


class FurnitureItemView(BaseModel):
    item_key: str
    model_key: str | None = None
    glb_url: str | None = None
    pos: list[float]
    rot: list[float]
    scale: list[float]


class FurnitureCatalogItemResponse(BaseModel):
    model_key: str
    name: str | None = None
    furniture_type: str | None = None
    glb_url: str | None = None
    usdz_url: str | None = None
    width: float
    depth: float
    height: float


class FurnitureCatalogResponse(BaseModel):
    items: list[FurnitureCatalogItemResponse]


class CatalogResolveRequestItem(BaseModel):
    identifier: str
    category: str
    model_file_name: str | None = None  # 스캔에 모델이 없으면 null


class CatalogResolveRequest(BaseModel):
    objects: list[CatalogResolveRequestItem]


class CatalogResolveResultItem(BaseModel):
    identifier: str
    usdz_url: str | None = None


class CatalogResolveResponse(BaseModel):
    results: list[CatalogResolveResultItem]


class VersionDetailResponse(BaseModel):
    version_id: int
    room_id: int
    parent_version_id: int | None = None
    version_type: str
    version_no: int
    version_name: str | None = None
    status: str = "READY"
    created_at: datetime | None = None
    room_shell_url: str | None = None
    converted_glb_url: str | None = None
    layout_json_url: str | None = None
    unity_layout_json_url: str | None = None
    usdz_empty_url: str | None = None
    model_urls: dict[str, str] = Field(default_factory=dict)
    model_usdz_urls: dict[str, str] = Field(default_factory=dict)
    objects: list[dict[str, Any]] = Field(default_factory=list)
    ios_objects: list[dict[str, Any]] = Field(default_factory=list)
    json_data: dict[str, Any] | None = None


class UserEditedVersionCreateRequest(BaseModel):
    parent_version_id: int
    version_name: str | None = None
    json_data: dict[str, Any] | None = None
    objects: list[dict[str, Any]] = Field(default_factory=list)
    ios_objects: list[dict[str, Any]] | None = None


class UserEditedVersionCreateResponse(BaseModel):
    version_id: int
    room_id: int
    parent_version_id: int
    version_type: str
    version_no: int
    version_name: str | None = None
    status: str = "READY"
    created_at: datetime | None = None


class UserEditedVersionRenameRequest(BaseModel):
    version_name: str = Field(min_length=1, max_length=100)


class UserEditedVersionRenameResponse(BaseModel):
    version_id: int
    room_id: int
    version_name: str
