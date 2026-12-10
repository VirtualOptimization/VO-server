"""`/fit` 아래 엔드포인트."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from server.api.v1.deps import get_current_user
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
