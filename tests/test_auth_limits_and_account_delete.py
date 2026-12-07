"""Auth attempt limits and account deletion through the real endpoints.

SQLite stands in for PostgreSQL; S3 and the verification email are mocked.
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api.v1 import deps
from server.api.v1.endpoints import auth
from server.core.config import settings
from server.core.security import create_access_token, hash_secret
from server.services import account_service, auth_service
from shared.models import EmailVerificationCode, FurnitureModel, RefreshToken, Room, User, Version

EMAIL = "visitor@example.com"
PASSWORD = "Password!1"


@compiles(JSONB, "sqlite")
def _jsonb_as_json(type_, compiler, **kwargs):
    return "JSON"


@pytest.fixture
def api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    # PostgreSQL처럼 ON DELETE CASCADE / SET NULL 이 동작하게 한다.
    event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    tables = [m.__table__ for m in (User, Room, Version, FurnitureModel, EmailVerificationCode, RefreshToken)]
    User.metadata.create_all(engine, tables=tables)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(auth, "SessionLocal", factory)
    monkeypatch.setattr(deps, "SessionLocal", factory)
    monkeypatch.setattr(settings, "jwt_secret_key", "test-secret-key-that-is-32-bytes!")
    monkeypatch.setattr(settings, "email_verification_debug", False)
    sent = MagicMock()
    monkeypatch.setattr(auth_service, "send_email_verification_code", sent)
    app = FastAPI()
    app.include_router(auth.router, prefix="/api/auth")
    with TestClient(app) as client:
        yield client, factory, sent
    engine.dispose()


def _send_code(client, sent):
    response = client.post("/api/auth/email/send-code", json={"email": EMAIL})
    assert response.status_code == 200, response.text
    return sent.call_args.args[1]


def _age_codes(factory, seconds):
    with factory() as db:
        for row in db.query(EmailVerificationCode):
            row.created_at = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        db.commit()


def _wrong(code):
    return f"{(int(code) + 1) % 1_000_000:06d}"


# ── 인증번호 ──────────────────────────────────────────────────────────────────

def test_resend_waits_sixty_seconds(api):
    client, factory, sent = api
    _send_code(client, sent)
    response = client.post("/api/auth/email/send-code", json={"email": EMAIL})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) <= 60

    _age_codes(factory, 61)
    assert client.post("/api/auth/email/send-code", json={"email": EMAIL}).status_code == 200


def test_daily_code_limit(api):
    client, factory, sent = api
    with factory() as db:
        now = datetime.now(timezone.utc)
        db.add_all(
            EmailVerificationCode(email=EMAIL, code_hash="x", expires_at=now, created_at=now - timedelta(hours=i + 1))
            for i in range(auth_service.EMAIL_CODE_DAILY_LIMIT)
        )
        db.commit()
    response = client.post("/api/auth/email/send-code", json={"email": EMAIL})
    assert response.status_code == 429
    assert "오늘" in response.json()["detail"]
    sent.assert_not_called()


def test_code_locks_after_five_attempts_even_with_right_code(api):
    client, _, sent = api
    code = _send_code(client, sent)
    for remaining in (4, 3, 2, 1):
        response = client.post("/api/auth/email/verify", json={"email": EMAIL, "code": _wrong(code)})
        assert response.status_code == 400
        assert f"{remaining}회" in response.json()["detail"]
    assert client.post("/api/auth/email/verify", json={"email": EMAIL, "code": _wrong(code)}).status_code == 429
    # 다섯 번을 다 쓴 코드는 맞는 번호여도 받지 않는다.
    assert client.post("/api/auth/email/verify", json={"email": EMAIL, "code": code}).status_code == 429


def test_new_code_after_lock_can_be_verified(api):
    client, factory, sent = api
    code = _send_code(client, sent)
    for _ in range(auth_service.EMAIL_CODE_MAX_ATTEMPTS):
        client.post("/api/auth/email/verify", json={"email": EMAIL, "code": _wrong(code)})
    _age_codes(factory, 61)
    new_code = _send_code(client, sent)
    response = client.post("/api/auth/email/verify", json={"email": EMAIL, "code": new_code})
    assert response.status_code == 200
    assert response.json()["verified"] is True


# ── 로그인 잠금 ───────────────────────────────────────────────────────────────

@pytest.fixture
def member(api):
    client, factory, sent = api
    with factory() as db:
        db.add(User(id=1, login_id="member", password_hash=hash_secret(PASSWORD), email=EMAIL, is_email_verified=True))
        db.commit()
    return client, factory


def _login(client, password):
    return client.post("/api/auth/login", json={"login_id": "member", "password": password})


def test_login_locks_after_five_wrong_passwords(member):
    client, _ = member
    for _ in range(auth_service.LOGIN_MAX_FAILED_ATTEMPTS - 1):
        assert _login(client, "wrong-pass").status_code == 401
    locked = _login(client, "wrong-pass")
    assert locked.status_code == 429
    assert "15분" in locked.json()["detail"]
    # 잠긴 동안은 맞는 비밀번호도 막는다.
    assert _login(client, PASSWORD).status_code == 429


def test_lock_expires_and_success_resets_count(member):
    client, factory = member
    for _ in range(auth_service.LOGIN_MAX_FAILED_ATTEMPTS):
        _login(client, "wrong-pass")
    with factory() as db:
        db.get(User, 1).locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
    assert _login(client, PASSWORD).status_code == 200
    with factory() as db:
        user = db.get(User, 1)
        assert user.failed_login_count == 0
        assert user.locked_until is None


def test_success_before_limit_resets_count(member):
    client, factory = member
    for _ in range(auth_service.LOGIN_MAX_FAILED_ATTEMPTS - 1):
        _login(client, "wrong-pass")
    assert _login(client, PASSWORD).status_code == 200
    for _ in range(auth_service.LOGIN_MAX_FAILED_ATTEMPTS - 1):
        assert _login(client, "wrong-pass").status_code == 401


# ── 회원 탈퇴 ─────────────────────────────────────────────────────────────────

@pytest.fixture
def account(member, monkeypatch):
    client, factory = member
    with factory() as db:
        db.add(User(id=2, login_id="other", password_hash="unused", email="other@example.com"))
        db.add_all([
            Room(id=1, user_id=1, confirm_code="111111", status="COMPLETED"),
            Room(id=2, user_id=2, confirm_code="222222", status="COMPLETED"),
            Version(id=1, room_id=1, version_type="ORIGINAL", version_no=1),
            FurnitureModel(id=1, user_id=1, model_key="mine", width=1, depth=1, height=1),
            FurnitureModel(id=2, user_id=2, model_key="theirs", width=1, depth=1, height=1),
            FurnitureModel(id=3, user_id=None, model_key="catalog", width=1, depth=1, height=1),
            RefreshToken(user_id=1, token_hash="h", expires_at=datetime.now(timezone.utc)),
            EmailVerificationCode(email=EMAIL, code_hash="x", expires_at=datetime.now(timezone.utc)),
        ])
        db.commit()
    store = {
        "member/scans/1/origin/room_data.json",
        "member/scans/1/user_edits/version_2/layout.json",
        "member/scans/10/origin/room_data.json",  # 다른 방 id(10)는 prefix가 겹쳐도 지우면 안 된다
        "member/furniture/mine.usdc",
        "member/furniture/mine.glb",
        "other/scans/2/origin/room_data.json",
        "other/furniture/theirs.glb",
    }
    deleted = []
    monkeypatch.setattr(account_service, "list_keys", lambda prefix: sorted(k for k in store if k.startswith(prefix)))
    monkeypatch.setattr(account_service, "delete_objects", lambda keys: deleted.extend(keys))
    headers = {"Authorization": f"Bearer {create_access_token('1')}"}
    return client, factory, headers, deleted


def test_delete_account_removes_only_my_data(account):
    client, factory, headers, deleted = account
    response = client.delete("/api/auth/me", headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["deleted_s3_object_count"] == 4
    assert sorted(deleted) == [
        "member/furniture/mine.glb",
        "member/furniture/mine.usdc",
        "member/scans/1/origin/room_data.json",
        "member/scans/1/user_edits/version_2/layout.json",
    ]
    with factory() as db:
        assert db.get(User, 1) is None
        assert db.query(Room).filter(Room.id == 1).count() == 0
        assert db.query(Version).count() == 0
        assert db.query(RefreshToken).count() == 0
        assert db.query(EmailVerificationCode).count() == 0
        assert {m.id for m in db.query(FurnitureModel)} == {2, 3}
        assert db.get(User, 2) is not None and db.get(Room, 2) is not None
    # 지운 계정의 토큰으로는 더 이상 접근할 수 없다.
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_delete_account_waits_for_processing_room(account):
    client, factory, headers, deleted = account
    with factory() as db:
        db.get(Room, 1).optimization_status = "PROCESSING"
        db.commit()
    assert client.delete("/api/auth/me", headers=headers).status_code == 409
    assert deleted == []
    with factory() as db:
        assert db.get(User, 1) is not None


def test_delete_account_requires_login(api):
    client, _, _ = api
    assert client.delete("/api/auth/me").status_code == 401
