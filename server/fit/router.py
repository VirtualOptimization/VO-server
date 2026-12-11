"""`/fit` 아래 엔드포인트."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from server.api.v1.deps import get_current_user
from server.fit import criteria
from server.fit.schemas import CheckRequest, CheckResponse, Rule
from server.fit.service import check_layout, load_base, owned_version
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
    return [Rule(code=c.code, title=c.title, source=c.source, value_m=c.value_m) for c in criteria.all_criteria()]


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
