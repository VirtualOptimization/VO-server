"""/fit 하위 앱이 기존 서버 주소와 로그인을 그대로 쓰는지 확인한다."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api.v1 import deps
from server.core.config import settings
from server.core.security import create_access_token
from server.main import app
from shared.models import User


@pytest.fixture
def client(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    User.metadata.create_all(engine, tables=[User.__table__])
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        db.add(User(id=1, login_id="member", password_hash="unused", email="member@example.com"))
        db.commit()
    monkeypatch.setattr(deps, "SessionLocal", factory)
    monkeypatch.setattr(settings, "jwt_secret_key", "test-secret-key-that-is-32-bytes!")
    with TestClient(app) as c:
        yield c
    engine.dispose()


def test_fit_health(client):
    assert client.get("/fit/health").json() == {"status": "ok"}


def test_fit_me_needs_login(client):
    assert client.get("/fit/me").status_code == 401


def test_fit_me_accepts_existing_token(client):
    headers = {"Authorization": f"Bearer {create_access_token('1')}"}
    response = client.get("/fit/me", headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"user_id": 1, "login_id": "member"}


def test_fit_has_own_docs_and_existing_api_stays(client):
    spec = client.get("/fit/openapi.json").json()
    assert {"/health", "/me", "/criteria", "/rooms/{room_id}/check"} <= set(spec["paths"])
    assert not any(path.startswith("/api") for path in spec["paths"])
    assert client.get("/health").json() == {"status": "ok"}
    assert "/api/auth/login" in client.get("/openapi.json").json()["paths"]
