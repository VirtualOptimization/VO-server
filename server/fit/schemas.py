from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CheckRequest(BaseModel):
    version_id: int = Field(description="판정할 배치의 기준 버전 (GET /api/rooms/{room_id} 의 버전 id)")
    # POST /api/rooms/{room_id}/versions 와 같은 형식: iOS는 ios_objects, Unity는 objects.
    # 새 가구는 {"identifier", "operation": "create", "category", "center", "dimensions", "rotation"} 로 보낸다.
    # 새 가구든 있던 가구든 "usage": {"kind", "opening", "drawer_m", "door_leaf_m"}를 붙이면
    # 그 가구 종류의 기준과 제품 치수로 판정한다 (형식: server/fit/furniture_rules.py FurnitureUsage).
    ios_objects: list[dict[str, Any]] | None = Field(default=None, description="iOS(RoomPlan) 좌표의 변경 목록")
    objects: list[dict[str, Any]] | None = Field(default=None, description="Unity 좌표의 변경 목록")
    focus_identifier: str | None = Field(
        default=None, description="지금 옮기고 있는 가구. 주면 이 가구와 관련된 문제로 결과 색과 문장을 정해요"
    )

    @model_validator(mode="after")
    def _one_side(self):
        if self.ios_objects is not None and self.objects:
            raise ValueError("ios_objects와 objects 중 하나만 보내주세요.")
        return self


class Rule(BaseModel):
    code: str
    title: str
    source: str
    value_m: float | None = None
    estimated: bool = Field(default=False, description="제품 치수를 몰라 대표값으로 계산했으면 true")


Level = Literal["fail", "caution", "ok"]


class Issue(BaseModel):
    code: str
    level: Level
    message: str = Field(description="앱에 보여 줄 쉬운 문장")
    detail: str = Field(description="문장을 눌렀을 때 펼칠 측정값")
    items: list[str] = Field(description="관련 가구·문 identifier")
    involves_focus: bool
    region: list[list[float]] = Field(description="방에서 칠할 영역 [x, z] 꼭짓점 (요청과 같은 좌표계)")
    rule: Rule


class MissingInput(BaseModel):
    identifier: str
    field: Literal["opening", "drawer_m", "door_leaf_m"] | None = Field(
        description="사용자에게 물어볼 usage 값. null이면 이 가구에 맞는 기준이 없음"
    )
    message: str = Field(description="앱에 보여 줄 문장")


class CheckResponse(BaseModel):
    level: Level = Field(description="fail=빨강(안 돼요), caution=노랑(불편해요), ok=초록(괜찮아요)")
    message: str = Field(description="안내 한 줄: 가장 중요한 문제 하나")
    issues: list[Issue] = Field(description="중요한 순서로 정렬")
    missing: list[MissingInput] = Field(
        default_factory=list, description="usage를 보낸 가구 중 정확히 판정하려면 더 필요한 값"
    )
    coordinate_space: Literal["ios", "unity"]
    elapsed_ms: float


class UseZone(BaseModel):
    identifier: str
    name: str = Field(description="가구 이름 (침대, 책상 …)")
    level: Level = Field(description="이 가구의 사용 공간 판정. 즉시 판정과 같은 기준")
    rule: Rule
    free_m: float = Field(description="면 전체가 트인 깊이 (m)")
    clear_width_m: float = Field(description="기준 깊이까지 이어서 트인 폭 (m)")
    blocked_by: list[str] = Field(description="이 공간에 들어와 있는 가구")
    use_zone: list[list[float]] = Field(description="가구를 쓰려면 비어 있어야 하는 바닥 영역 [x, z]")


class DoorZone(BaseModel):
    identifier: str
    swing_zone: list[list[float]] = Field(description="문이 열리는 바닥 영역 [x, z]")
    rule: Rule


class ZonesResponse(BaseModel):
    level: Level = Field(description="방 전체 판정 (저장된 배치 기준)")
    message: str
    items: list[UseZone]
    doors: list[DoorZone]
    issues: list[Issue] = Field(description="즉시 판정과 같은 형식")
    coordinate_space: Literal["ios", "unity"]
    elapsed_ms: float


class SuggestRequest(CheckRequest):
    focus_identifier: str = Field(description="들이려는 새 가구. 이 가구 자리는 그대로 두고 다른 가구를 옮겨요")


class Move(BaseModel):
    identifier: str
    name: str = Field(description="가구 이름 (책상, 침대 …)")
    center: list[float] = Field(description="옮긴 뒤 중심 [x, y, z] (요청과 같은 좌표계)")
    rotation: list[float] | None = Field(description="회전 (옮기기 전과 같음)")
    offset: list[float] = Field(description="바닥에서 옮기는 양 [x, z] (m)")
    distance_m: float
    carried: bool = Field(description="짝인 책상을 따라 같이 움직이는 의자면 true")


class CheckResult(BaseModel):
    level: Level
    message: str
    issues: list[Issue]


class Suggestion(BaseModel):
    message: str = Field(description="예: 책상을 60cm 옮기면 들어가요")
    moves: list[Move]
    after: CheckResult = Field(description="이 안대로 옮겼을 때의 즉시 판정")


class Place(BaseModel):
    message: str = Field(description="예: 80cm 옮겨 놓으면 들어가요")
    center: list[float] = Field(description="새 가구를 둘 중심 [x, y, z] (요청과 같은 좌표계)")
    rotation: list[float] = Field(description="새 가구 회전 [0, yaw, 0] (라디안)")
    offset: list[float] = Field(description="처음 놓으려던 자리에서 옮기는 양 [x, z] (m)")
    distance_m: float
    turn_deg: int = Field(description="처음 방향에서 돌린 각도 (0, 90, 180, 270)")
    after: CheckResult = Field(description="이 자리에 놓았을 때의 즉시 판정 (항상 ok)")


class SuggestResponse(BaseModel):
    verdict: Literal["fits", "move_others", "no_fit"] = Field(
        description="fits=그대로 놓아도 돼요, move_others=다른 가구를 옮기면 들어가요, no_fit=다른 가구를 옮겨도 여기는 안 돼요 (places에 다른 자리가 있을 수 있음)"
    )
    message: str
    before: CheckResult = Field(description="옮기기 전 즉시 판정")
    suggestions: list[Suggestion] = Field(description="여기 두려면: 다른 가구를 옮기는 안 최대 3개. 초록이 되는 안 → 옮기는 가구 수 → 이동 거리 순")
    places: list[Place] = Field(description="아니면: 다른 가구는 그대로 두고 새 가구가 그대로 들어가는 자리 최대 3개. 가까운 순")
    timed_out: bool = Field(description="시간 제한으로 찾기를 일찍 멈췄으면 true")
    coordinate_space: Literal["ios", "unity"]
    elapsed_ms: float
