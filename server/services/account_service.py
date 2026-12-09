"""Account deletion: remove a user and everything they created.

App Store review requires that an account created in the app can also be deleted
from the app. Deleting the account removes the user's rooms (with their versions
and any exhibition events built on them), their furniture models, every S3 object
under those rooms and models, their refresh tokens and their email verification
codes.
"""

from __future__ import annotations

import logging

from fastapi import HTTPException
from sqlalchemy import or_
from sqlalchemy.orm import Session

from server.api.v1.endpoints.rooms_common import _safe_s3_segment, _scan_root, _user_s3_segment
from server.core.s3 import delete_objects, list_keys
from shared.models.email_verification_code import EmailVerificationCode
from shared.models.furniture_model import FurnitureModel
from shared.models.room import Room
from shared.models.user import User

logger = logging.getLogger(__name__)

PROCESSING = "PROCESSING"


def _user_s3_prefixes(user: User, rooms: list[Room], models: list[FurnitureModel]) -> list[str]:
    """S3 prefixes that hold only this user's files.

    Each prefix ends in the room id or the furniture model's random key, so it
    cannot reach another user's files even if two login IDs share an S3 segment.
    """
    owner_segment = _user_s3_segment(user)
    prefixes = [f"{_scan_root(str(room.id), owner_segment)}/" for room in rooms]
    furniture_segment = _safe_s3_segment(user.login_id, f"user_{user.id}")
    prefixes += [f"{furniture_segment}/furniture/{model.model_key}." for model in models]
    return prefixes


def delete_user_account(db: Session, user_id: int) -> int:
    """Delete the user's data and account; returns how many S3 objects were removed.

    S3 objects go first: if that fails nothing in the database has changed and the
    request can simply be retried. Rooms or furniture still being processed are
    rejected, because a worker could write new files after they were deleted.
    """
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="사용자를 찾을 수 없습니다.")

    rooms = db.query(Room).filter(Room.user_id == user.id).all()
    models = db.query(FurnitureModel).filter(FurnitureModel.user_id == user.id).all()
    if any(room.status == PROCESSING or room.optimization_status == PROCESSING for room in rooms) or any(
        model.status == PROCESSING for model in models
    ):
        raise HTTPException(
            status_code=409,
            detail="처리 중인 방이나 가구가 있어 탈퇴할 수 없습니다. 잠시 후 다시 시도해주세요.",
        )

    keys = [key for prefix in _user_s3_prefixes(user, rooms, models) for key in list_keys(prefix)]
    delete_objects(keys)

    email_filters = [EmailVerificationCode.user_id == user.id]
    if user.email:
        email_filters.append(EmailVerificationCode.email == user.email)
    db.query(EmailVerificationCode).filter(or_(*email_filters)).delete(synchronize_session=False)
    for model in models:
        db.delete(model)
    for room in rooms:
        db.delete(room)
    db.delete(user)
    db.commit()
    logger.info("Deleted account user_id=%s rooms=%s furniture=%s s3_objects=%s", user_id, len(rooms), len(models), len(keys))
    return len(keys)
