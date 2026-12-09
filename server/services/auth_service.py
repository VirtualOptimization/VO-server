"""Authentication service logic for signup and email verification."""

from __future__ import annotations

import logging
import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy.orm import Session

from server.core.config import settings
from server.core.security import decode_access_token, hash_secret, verify_secret
from server.schemas.auth import SignupRequest
from server.services.email_service import send_email_verification_code
from shared.models.email_verification_code import EmailVerificationCode
from shared.models.refresh_token import RefreshToken
from shared.models.user import User

logger = logging.getLogger(__name__)

EMAIL_CODE_EXPIRE_SECONDS = 5 * 60
# 6자리 코드를 맞히려면 평균 50만 번이 필요하므로 코드 하나당 5번만 시도할 수 있게 한다.
EMAIL_CODE_MAX_ATTEMPTS = 5
# 같은 이메일로 메일을 연달아 보내 V-O 메일 계정을 스팸 발송에 쓰지 못하게 한다.
EMAIL_CODE_RESEND_INTERVAL_SECONDS = 60
EMAIL_CODE_DAILY_LIMIT = 10
# 비밀번호를 연속으로 틀리면 잠시 로그인을 막는다.
LOGIN_MAX_FAILED_ATTEMPTS = 5
LOGIN_LOCK_MINUTES = 15
REFRESH_TOKEN_EXPIRE_DAYS = 30
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime) -> datetime:
    """Treat a timestamp read back without a timezone (SQLite) as UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _too_many_requests(detail: str, retry_after_seconds: int) -> HTTPException:
    return HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": str(max(1, retry_after_seconds))},
    )


def _hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_email(email: str) -> str:
    normalized = normalize_email(email)
    if not EMAIL_PATTERN.match(normalized):
        raise HTTPException(status_code=400, detail="올바른 이메일 형식이 아닙니다.")
    return normalized


def validate_password(password: str, password_confirm: str) -> None:
    if password != password_confirm:
        raise HTTPException(status_code=400, detail="비밀번호가 일치하지 않습니다.")
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="비밀번호는 8자 이상이어야 합니다.")
    if not re.search(r"[A-Z]", password) and not re.search(r"[^A-Za-z0-9]", password):
        raise HTTPException(status_code=400, detail="비밀번호는 대문자 또는 특수기호를 포함해야 합니다.")


def create_email_verification_code(db: Session, email: str) -> tuple[str, int]:
    normalized_email = validate_email(email)

    existing_user = db.query(User).filter(User.email == normalized_email).first()
    if existing_user is not None:
        raise HTTPException(status_code=409, detail="이미 가입된 이메일입니다.")

    now = _now()
    recent_sent_at = [
        _aware(created_at)
        for (created_at,) in db.query(EmailVerificationCode.created_at)
        .filter(
            EmailVerificationCode.email == normalized_email,
            EmailVerificationCode.purpose == "SIGNUP",
            EmailVerificationCode.created_at >= now - timedelta(days=1),
        )
        .order_by(EmailVerificationCode.created_at.desc())
    ]
    if recent_sent_at:
        wait_seconds = EMAIL_CODE_RESEND_INTERVAL_SECONDS - int((now - recent_sent_at[0]).total_seconds())
        if wait_seconds > 0:
            raise _too_many_requests(f"인증번호는 {wait_seconds}초 후에 다시 요청할 수 있습니다.", wait_seconds)
    if len(recent_sent_at) >= EMAIL_CODE_DAILY_LIMIT:
        retry_after = int((recent_sent_at[-1] + timedelta(days=1) - now).total_seconds())
        raise _too_many_requests("오늘 요청할 수 있는 인증번호 횟수를 모두 사용했습니다. 내일 다시 시도해주세요.", retry_after)

    code = f"{secrets.randbelow(1_000_000):06d}"
    expires_at = _now() + timedelta(seconds=EMAIL_CODE_EXPIRE_SECONDS)
    verification = EmailVerificationCode(
        email=normalized_email,
        code_hash=hash_secret(code),
        purpose="SIGNUP",
        expires_at=expires_at,
    )
    db.add(verification)
    db.commit()

    send_email_verification_code(normalized_email, code, EMAIL_CODE_EXPIRE_SECONDS)
    return code, EMAIL_CODE_EXPIRE_SECONDS


def verify_email_code(db: Session, email: str, code: str) -> str:
    normalized_email = validate_email(email)
    verification = (
        db.query(EmailVerificationCode)
        .filter(
            EmailVerificationCode.email == normalized_email,
            EmailVerificationCode.purpose == "SIGNUP",
            EmailVerificationCode.verified_at.is_(None),
        )
        .order_by(EmailVerificationCode.created_at.desc(), EmailVerificationCode.id.desc())
        .first()
    )
    if verification is None:
        raise HTTPException(status_code=404, detail="인증번호 요청 내역이 없습니다.")
    if _aware(verification.expires_at) < _now():
        raise HTTPException(status_code=400, detail="인증번호가 만료되었습니다.")

    # 비교하기 전에 시도 1회를 먼저 원자적으로 차감한다. 동시에 여러 요청을 보내도
    # 코드 하나당 EMAIL_CODE_MAX_ATTEMPTS번을 넘겨 맞혀 볼 수 없다.
    reserved = (
        db.query(EmailVerificationCode)
        .filter(
            EmailVerificationCode.id == verification.id,
            EmailVerificationCode.attempt_count < EMAIL_CODE_MAX_ATTEMPTS,
        )
        .update(
            {EmailVerificationCode.attempt_count: EmailVerificationCode.attempt_count + 1},
            synchronize_session=False,
        )
    )
    db.commit()
    if not reserved:
        raise _too_many_requests(
            "인증번호를 너무 많이 틀렸습니다. 인증번호를 다시 요청해주세요.", EMAIL_CODE_RESEND_INTERVAL_SECONDS
        )
    db.refresh(verification)

    if not verify_secret(code, verification.code_hash):
        remaining = EMAIL_CODE_MAX_ATTEMPTS - verification.attempt_count
        if remaining <= 0:
            raise _too_many_requests(
                "인증번호를 너무 많이 틀렸습니다. 인증번호를 다시 요청해주세요.", EMAIL_CODE_RESEND_INTERVAL_SECONDS
            )
        raise HTTPException(status_code=400, detail=f"인증번호가 일치하지 않습니다. (남은 횟수 {remaining}회)")

    verification.verified_at = _now()
    db.commit()
    return normalized_email


def create_user_after_email_verification(db: Session, request: SignupRequest) -> User:
    normalized_email = validate_email(request.email)
    login_id = request.login_id.strip()
    nickname = request.nickname.strip()
    if not login_id:
        raise HTTPException(status_code=400, detail="아이디를 입력해주세요.")
    if not nickname:
        raise HTTPException(status_code=400, detail="이름을 입력해주세요.")

    validate_password(request.password, request.password_confirm)

    if db.query(User).filter(User.login_id == login_id).first() is not None:
        raise HTTPException(status_code=409, detail="이미 사용 중인 아이디입니다.")
    if db.query(User).filter(User.email == normalized_email).first() is not None:
        raise HTTPException(status_code=409, detail="이미 가입된 이메일입니다.")

    verification = (
        db.query(EmailVerificationCode)
        .filter(
            EmailVerificationCode.email == normalized_email,
            EmailVerificationCode.purpose == "SIGNUP",
            EmailVerificationCode.verified_at.is_not(None),
        )
        .order_by(EmailVerificationCode.verified_at.desc(), EmailVerificationCode.id.desc())
        .first()
    )
    if verification is None:
        raise HTTPException(status_code=400, detail="이메일 인증이 필요합니다.")
    if _aware(verification.expires_at) < _now():
        raise HTTPException(status_code=400, detail="이메일 인증이 만료되었습니다.")

    user = User(
        login_id=login_id,
        password_hash=hash_secret(request.password),
        email=normalized_email,
        nickname=nickname,
        is_email_verified=True,
    )
    db.add(user)
    db.flush()
    verification.user_id = user.id
    db.commit()
    db.refresh(user)
    return user


def should_return_debug_code() -> bool:
    return settings.email_verification_debug


def _locked_response(locked_until: datetime) -> HTTPException:
    seconds = int((locked_until - _now()).total_seconds())
    minutes = max(1, -(-seconds // 60))
    return _too_many_requests(
        f"비밀번호를 {LOGIN_MAX_FAILED_ATTEMPTS}번 틀려 로그인이 잠겼습니다. {minutes}분 후에 다시 시도해주세요.",
        seconds,
    )


def authenticate_user(db: Session, login_id: str, password: str) -> User:
    user = db.query(User).filter(User.login_id == login_id.strip()).first()
    if user is None:
        raise HTTPException(status_code=401, detail="아이디 또는 비밀번호가 일치하지 않습니다.")

    if user.locked_until is not None:
        locked_until = _aware(user.locked_until)
        if locked_until > _now():
            raise _locked_response(locked_until)
        # 잠금이 풀렸으면 다시 LOGIN_MAX_FAILED_ATTEMPTS번 시도할 수 있다.
        user.failed_login_count = 0
        user.locked_until = None
        db.commit()

    # 비밀번호를 비교하기 전에 시도 1회를 원자적으로 차감한다. 동시에 여러 요청을
    # 보내도 잠기기 전까지 LOGIN_MAX_FAILED_ATTEMPTS번만 맞혀 볼 수 있다.
    reserved = (
        db.query(User)
        .filter(User.id == user.id, User.failed_login_count < LOGIN_MAX_FAILED_ATTEMPTS)
        .update({User.failed_login_count: User.failed_login_count + 1}, synchronize_session=False)
    )
    db.commit()
    db.refresh(user)
    if not reserved:
        if user.locked_until is None:
            user.locked_until = _now() + timedelta(minutes=LOGIN_LOCK_MINUTES)
            db.commit()
        raise _locked_response(_aware(user.locked_until))

    if not verify_secret(password, user.password_hash):
        if user.failed_login_count >= LOGIN_MAX_FAILED_ATTEMPTS:
            user.locked_until = _now() + timedelta(minutes=LOGIN_LOCK_MINUTES)
            db.commit()
            raise _locked_response(_aware(user.locked_until))
        raise HTTPException(status_code=401, detail="아이디 또는 비밀번호가 일치하지 않습니다.")

    user.failed_login_count = 0
    user.locked_until = None
    db.commit()
    return user


def create_refresh_token(db: Session, user: User) -> str:
    token = secrets.token_urlsafe(48)
    refresh_token = RefreshToken(
        user_id=user.id,
        token_hash=_hash_refresh_token(token),
        expires_at=_now() + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
    )
    db.add(refresh_token)
    db.commit()
    return token


def get_user_by_refresh_token(db: Session, token: str) -> User:
    refresh_token = (
        db.query(RefreshToken)
        .filter(RefreshToken.token_hash == _hash_refresh_token(token))
        .first()
    )
    if refresh_token is None:
        raise HTTPException(status_code=401, detail="유효하지 않은 refresh token입니다.")
    if refresh_token.revoked_at is not None:
        raise HTTPException(status_code=401, detail="폐기된 refresh token입니다.")
    if _aware(refresh_token.expires_at) < _now():
        raise HTTPException(status_code=401, detail="만료된 refresh token입니다.")

    return refresh_token.user


def revoke_refresh_token(db: Session, token: str) -> None:
    refresh_token = (
        db.query(RefreshToken)
        .filter(RefreshToken.token_hash == _hash_refresh_token(token))
        .first()
    )
    if refresh_token is None:
        raise HTTPException(status_code=401, detail="유효하지 않은 refresh token입니다.")

    refresh_token.revoked_at = _now()
    db.commit()


def get_user_by_access_token(db: Session, token: str) -> User:
    payload = decode_access_token(token)
    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject.isdigit():
        raise HTTPException(status_code=401, detail="유효하지 않은 인증 토큰입니다.")

    user = db.get(User, int(subject))
    if user is None:
        raise HTTPException(status_code=401, detail="사용자를 찾을 수 없습니다.")
    return user
