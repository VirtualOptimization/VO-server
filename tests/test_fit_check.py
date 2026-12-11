"""즉시 판정 API (/fit/rooms/{room_id}/check).

판정 로직은 canonical problem으로, API는 RoomPlan JSON + SQLite + S3 mock으로 확인한다.
"""
import copy
import math
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api.v1 import deps
from server.core.config import settings
from server.core.security import create_access_token
from server.fit import router as fit_router
from server.fit import service
from server.fit.frames import build_frames
from server.fit.judge import judge_problem
from server.main import app
from server.services.transform import convert_roomplan_to_optimizer_payload
from server.services.transform.unity_roomplan import normalize_roomplan_for_unity
from shared.models import Room, User, Version


@compiles(JSONB, "sqlite")
def _jsonb_as_json(type_, compiler, **kwargs):
    return "JSON"


# ── 판정 로직 (canonical 좌표) ─────────────────────────────────────────────────

def _problem(extra=()):
    """3.6 x 3.2 m 방, 서쪽 벽 북쪽에 문 (tests/test_layout_scoring.py와 같은 방)."""
    from test_layout_scoring import _room

    problem = _room()
    problem["movable_items"].extend(copy.deepcopy(list(extra)))
    return problem


def _shelf(pos, rotation=0.0):
    return {"id": "new", "type": "shelf", "extent": [0.8, 0.4, 1.0], "pos": [pos[0], pos[1], 1.0],
            "rotation_y_deg": rotation, "front_vector_2d": [0.0, -1.0]}


def test_clean_room_is_ok():
    result = judge_problem(_problem(), "desk")
    assert result == {"level": "ok", "message": "여기 괜찮아요", "issues": []}


def test_overlap_is_fail_with_overlap_region():
    result = judge_problem(_problem([_shelf((2.6, 1.0))]), "new")
    assert result["level"] == "fail"
    assert result["message"] == "침대와 겹쳐요"
    top = result["issues"][0]
    assert top["code"] == "collision" and set(top["items"]) == {"new", "bed"}
    xs = [p[0] for p in top["region"]]
    ys = [p[1] for p in top["region"]]
    # 책장 (2.2~3.0, 0.8~1.2)과 침대 (2.05~3.15, 0~1.1)의 겹친 부분
    assert min(xs) == pytest.approx(2.2) and max(xs) == pytest.approx(3.0)
    assert min(ys) == pytest.approx(0.8) and max(ys) == pytest.approx(1.1)


def test_blocking_door_is_fail():
    result = judge_problem(_problem([_shelf((0.2, 2.7), rotation=90.0)]), "new")
    assert result["level"] == "fail"
    assert result["message"] == "문이 끝까지 열리지 않아요"
    assert result["issues"][0]["rule"]["code"] == "door_swing"


def test_new_piece_squeezing_desk_is_caution_and_names_both():
    # 의자 뒤 (y 2.0 근처)에 놓아 책상 앞 75cm를 줄인다.
    result = judge_problem(_problem([_shelf((1.8, 1.75))]), "new")
    assert result["level"] == "caution"
    desk = next(i for i in result["issues"] if i["code"] == "use_space.desk")
    assert desk["level"] == "caution" and desk["message"] == "의자를 빼고 앉기 빠듯해요"
    assert {"desk", "new"} <= set(desk["items"]) and desk["involves_focus"]
    assert desk["rule"]["source"].startswith("LH")
    assert "기준 75cm" in desk["detail"]


def test_problems_elsewhere_do_not_turn_new_piece_red():
    problem = _problem([_shelf((1.0, 1.5))])
    problem["movable_items"][1]["pos"] = [2.6, 0.6, 0.75]  # 기존 책상이 침대 위에 있음
    result = judge_problem(problem, "new")
    # 기존 가구끼리의 문제는 목록에는 남지만, 새 가구의 색과 문장은 바꾸지 않는다.
    assert result["level"] == "ok" and result["message"] == "여기 괜찮아요"
    assert any(i["code"] == "collision" and set(i["items"]) == {"bed", "desk"} for i in result["issues"])
    assert not any(i["involves_focus"] for i in result["issues"])

    # 옮기는 가구를 지정하지 않으면 방 전체 기준으로 판정한다.
    assert judge_problem(problem)["level"] == "fail"


# ── 좌표 변환 ─────────────────────────────────────────────────────────────────

THETA = math.radians(30)
OFFSET = (1.5, -2.0)
W, D = 4.0, 3.6


def _world(x, z, theta=0.0):
    """canonical (x, z) → RoomPlan 월드 (x, z)."""
    rx, rz = x + OFFSET[0], z + OFFSET[1]
    c, s = math.cos(theta), math.sin(theta)
    return rx * c - rz * s, rx * s + rz * c


def _rows(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0]


def _element(identifier, x, z, dims, theta=0.0, y=1.0, category=None):
    wx, wz = _world(x, z, theta)
    r0, r1, r2 = _rows(theta)
    element = {"identifier": identifier, "center": [wx, y, wz], "dimensions": dims,
               "transform": [r0, r1, r2, [wx, y, wz, 1.0]]}
    if category:
        element["category"] = category
    return element


def _roomplan(theta=0.0):
    """4.0 x 3.6 m 방: 서쪽 벽 북쪽에 문, 남동쪽 침대, 남쪽 벽에 테이블."""
    fx, fz = _world(W / 2, D / 2, theta)
    c, s = math.cos(theta), math.sin(theta)
    floor = {"center": [fx, 0.0, fz], "dimensions": [W, D],
             "transform": [[c, 0.0, s, 0.0], [-s, 0.0, c, 0.0], [0.0, 1.0, 0.0, 0.0], [fx, 0.0, fz, 1.0]]}
    return {
        "floors": [floor],
        "walls": [
            _element("wall-w", 0.0, D / 2, [D, 2.4, 0.1], theta),
            _element("wall-e", W, D / 2, [D, 2.4, 0.1], theta),
            _element("wall-s", W / 2, 0.0, [W, 2.4, 0.1], theta),
            _element("wall-n", W / 2, D, [W, 2.4, 0.1], theta),
        ],
        "doors": [_element("door-1", 0.0, 3.0, [0.8, 2.0, 0.05], theta)],
        "windows": [],
        "objects": [
            _element("bed-1", 3.0, 1.0, [1.4, 0.5, 2.0], theta, y=0.25, category="bed"),
            _element("table-1", 1.0, 0.35, [1.2, 0.75, 0.6], theta, y=0.375, category="table"),
        ],
    }


def test_frames_map_canonical_back_to_world_and_unity():
    layout = _roomplan(THETA)
    frames = build_frames(layout, layout)
    canonical = convert_roomplan_to_optimizer_payload(layout)
    bed = next(o for o in canonical["scanned_objects"] if o["id"] == "bed-1")
    world = next(o for o in layout["objects"] if o["identifier"] == "bed-1")["center"]
    assert frames.to_ios(bed["pos"][:2]) == pytest.approx([world[0], world[2]], abs=2e-3)

    unity = normalize_roomplan_for_unity(layout)
    unity_bed = next(o for o in unity["objects"] if o["identifier"] == "bed-1")["center"]
    assert frames.to_unity(bed["pos"][:2]) == pytest.approx([unity_bed[0], unity_bed[2]], abs=2e-3)


# ── API ───────────────────────────────────────────────────────────────────────

ORIGINAL_URI = "s3://bucket/rooms/1/room_data.json"
UNITY_URI = "s3://bucket/rooms/1/room_data.unity.json"


def _new_box(x, z, space="ios"):
    if space == "unity":
        center = [x, 0.5, z]  # 이 방의 Unity 좌표는 canonical과 같다 (바닥이 방과 일치)
    else:
        wx, wz = _world(x, z)
        center = [wx, 0.5, wz]
    return {"identifier": "new-1", "operation": "create", "category": "storage", "display_name": "새 책장",
            "center": center, "dimensions": [0.8, 1.0, 0.4], "rotation": [0.0, 0.0, 0.0]}


@pytest.fixture
def api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    User.metadata.create_all(engine, tables=[User.__table__, Room.__table__, Version.__table__])
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        db.add_all([
            User(id=1, login_id="member", password_hash="unused", email="member@example.com"),
            User(id=2, login_id="other", password_hash="unused", email="other@example.com"),
            Room(id=1, user_id=1, confirm_code="AAAAAA", status="COMPLETED"),
            Version(id=10, room_id=1, version_type="ORIGINAL", version_no=0, s3_json_url=ORIGINAL_URI,
                    json_data={"unity_layout_json": UNITY_URI}),
        ])
        db.commit()
    layout = _roomplan()
    store = {ORIGINAL_URI: layout, UNITY_URI: normalize_roomplan_for_unity(layout)}
    loader = AsyncMock(side_effect=lambda uri, label: copy.deepcopy(store[uri]))
    monkeypatch.setattr(service, "_load_json_from_s3_uri", loader)
    monkeypatch.setattr(deps, "SessionLocal", factory)
    monkeypatch.setattr(fit_router, "SessionLocal", factory)
    monkeypatch.setattr(settings, "jwt_secret_key", "test-secret-key-that-is-32-bytes!")
    service.clear_cache()
    with TestClient(app) as client:
        yield client, loader
    service.clear_cache()
    engine.dispose()


def _auth(user_id=1):
    return {"Authorization": f"Bearer {create_access_token(str(user_id))}"}


def test_check_needs_login(api):
    client, _ = api
    assert client.post("/fit/rooms/1/check", json={"version_id": 10}).status_code == 401


def test_check_other_users_room_is_404(api):
    client, _ = api
    response = client.post("/fit/rooms/1/check", json={"version_id": 10}, headers=_auth(2))
    assert response.status_code == 404


def test_saved_layout_is_ok(api):
    client, _ = api
    response = client.post("/fit/rooms/1/check", json={"version_id": 10}, headers=_auth())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["level"] == "ok" and body["message"] == "여기 괜찮아요"
    assert body["coordinate_space"] == "ios" and body["elapsed_ms"] >= 0


def test_new_box_on_bed_is_fail_with_region_in_ios_frame(api):
    client, loader = api
    payload = {"version_id": 10, "ios_objects": [_new_box(3.0, 1.0)], "focus_identifier": "new-1"}
    body = client.post("/fit/rooms/1/check", json=payload, headers=_auth()).json()
    assert body["level"] == "fail"
    top = body["issues"][0]
    assert top["code"] == "collision" and set(top["items"]) == {"new-1", "bed-1"}
    xs = sorted({p[0] for p in top["region"]})
    zs = sorted({p[1] for p in top["region"]})
    # 상자 (2.6~3.4, 0.8~1.2)는 침대 안에 있으므로 겹친 영역 = 상자, 월드 좌표로 이동
    assert xs[0] == pytest.approx(2.6 + OFFSET[0], abs=1e-3) and xs[-1] == pytest.approx(3.4 + OFFSET[0], abs=1e-3)
    assert zs[0] == pytest.approx(0.8 + OFFSET[1], abs=1e-3) and zs[-1] == pytest.approx(1.2 + OFFSET[1], abs=1e-3)

    # 같은 버전은 두 번째부터 S3를 다시 읽지 않는다
    calls = loader.await_count
    client.post("/fit/rooms/1/check", json=payload, headers=_auth())
    assert loader.await_count == calls


def test_new_box_in_front_of_table_is_caution(api):
    client, _ = api
    payload = {"version_id": 10, "ios_objects": [_new_box(1.0, 1.0)], "focus_identifier": "new-1"}
    body = client.post("/fit/rooms/1/check", json=payload, headers=_auth()).json()
    assert body["level"] == "caution"
    assert body["message"] == "테이블에 앉기 빠듯해요"


def test_unity_request_gets_unity_region(api):
    client, _ = api
    payload = {"version_id": 10, "objects": [_new_box(3.0, 1.0, "unity")], "focus_identifier": "new-1"}
    response = client.post("/fit/rooms/1/check", json=payload, headers=_auth())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["coordinate_space"] == "unity" and body["level"] == "fail"
    xs = [p[0] for p in body["issues"][0]["region"]]
    assert min(xs) == pytest.approx(2.6, abs=1e-3) and max(xs) == pytest.approx(3.4, abs=1e-3)


def test_unknown_focus_is_400(api):
    client, _ = api
    payload = {"version_id": 10, "focus_identifier": "nope"}
    assert client.post("/fit/rooms/1/check", json=payload, headers=_auth()).status_code == 400


def test_criteria_list_has_sources(api):
    client, _ = api
    rules = client.get("/fit/criteria").json()
    codes = {r["code"] for r in rules}
    assert {"collision", "door_swing", "use_space.desk"} <= codes
    assert all(r["source"] for r in rules)
