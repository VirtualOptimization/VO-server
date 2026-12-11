from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CheckRequest(BaseModel):
    version_id: int = Field(description="판정할 배치의 기준 버전 (GET /api/rooms/{room_id} 의 버전 id)")
    # POST /api/rooms/{room_id}/versions 와 같은 형식: iOS는 ios_objects, Unity는 objects.
    # 새 가구는 {"identifier", "operation": "create", "category", "center", "dimensions", "rotation"} 로 보낸다.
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


class CheckResponse(BaseModel):
    level: Level = Field(description="fail=빨강(안 돼요), caution=노랑(불편해요), ok=초록(괜찮아요)")
    message: str = Field(description="안내 한 줄: 가장 중요한 문제 하나")
    issues: list[Issue] = Field(description="중요한 순서로 정렬")
    coordinate_space: Literal["ios", "unity"]
    elapsed_ms: float
