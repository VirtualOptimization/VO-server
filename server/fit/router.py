"""`/fit` 아래 엔드포인트."""
from __future__ import annotations

import asyncio

from typing import Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from server.api.v1.deps import get_current_user
from server.fit import criteria
from server.fit.schemas import CheckRequest, CheckResponse, Rule, SuggestRequest, SuggestResponse, ZonesResponse
from server.fit.service import check_layout, load_base, owned_version, suggest_layout, zones_layout
from shared.db import SessionLocal
from shared.models.user import User

router = APIRouter()


class FitMeResponse(BaseModel):
    user_id: int
    login_id: str


@router.get("/health", summary="상태 확인")
def health():
    return {"status": "ok"}


@router.get("/me", response_model=FitMeResponse, summary="로그인 확인")
def me(user: User = Depends(get_current_user)):
    """기존 `/api/auth/login`에서 받은 토큰이 여기서도 그대로 통하는지 확인한다."""
    return FitMeResponse(user_id=user.id, login_id=user.login_id)


@router.get("/criteria", response_model=list[Rule], summary="판정 기준 목록")
def list_criteria():
    """판정에 쓰는 기준값과 출처."""
    return [Rule(code=c.code, title=c.title, source=c.source, value_m=c.value_m, estimated=c.estimated) for c in criteria.all_criteria()]


@router.post("/rooms/{room_id}/check", response_model=CheckResponse, summary="즉시 판정")
async def check(room_id: int, payload: CheckRequest, user: User = Depends(get_current_user)):
    """가구를 옮길 때마다 호출: 어떤 기준을 어디서 어겼는지 돌려준다.

    배치는 저장하지 않는다. 같은 버전을 처음 판정할 때만 S3에서 읽고, 이후에는 메모리에서 바로 판정한다.
    """
    db = SessionLocal()
    try:
        version = owned_version(db, user.id, room_id, payload.version_id)
        base = await load_base(db, version, need_unity=bool(payload.objects))
    finally:
        db.close()
    return await asyncio.to_thread(
        check_layout, base, payload.ios_objects, payload.objects, payload.focus_identifier
    )


@router.post("/rooms/{room_id}/suggest", response_model=SuggestResponse, summary="최소 이동 제안")
async def suggest(room_id: int, payload: SuggestRequest, user: User = Depends(get_current_user)):
    """새 가구 자리는 그대로 두고, 다른 가구를 가장 적게 옮겨 들어가게 하는 안을 찾는다.

    본문은 즉시 판정과 같고 focus_identifier(새 가구)가 꼭 있어야 한다. 배치는 저장하지 않는다.
    """
    db = SessionLocal()
    try:
        version = owned_version(db, user.id, room_id, payload.version_id)
        base = await load_base(db, version, need_unity=bool(payload.objects))
    finally:
        db.close()
    return await asyncio.to_thread(
        suggest_layout, base, payload.ios_objects, payload.objects, payload.focus_identifier
    )


@router.get(
    "/rooms/{room_id}/versions/{version_id}/zones",
    response_model=ZonesResponse,
    summary="VR용 영역",
)
async def zones(
    room_id: int,
    version_id: int,
    space: Literal["unity", "ios"] = Query("unity", description="돌려받을 좌표계"),
    user: User = Depends(get_current_user),
):
    """저장된 배치에서 바닥에 그릴 영역을 돌려준다.

    가구마다 쓰려면 비어 있어야 하는 영역(판정 색 포함), 문이 열리는 영역, 즉시 판정과 같은 문제 목록.
    """
    db = SessionLocal()
    try:
        version = owned_version(db, user.id, room_id, version_id)
        base = await load_base(db, version, need_unity=False)
    finally:
        db.close()
    return await asyncio.to_thread(zones_layout, base, space)
