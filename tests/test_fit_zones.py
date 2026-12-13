"""VR용 영역 API: 저장된 배치에서 가구별 사용 공간, 문 열리는 영역, 문제 영역."""
import pytest

from server.fit import criteria as C
from server.fit.judge import judge_problem, zones_problem
from tests.test_fit_check import OFFSET, _auth, api  # noqa: F401  (api는 pytest fixture)
from tests.test_fit_scan_noise import _scanned_room

ZONES = "/fit/rooms/1/versions/10/zones"


def _item(body, identifier):
    return next(it for it in body["items"] if it["identifier"] == identifier)


def test_zones_needs_login(api):
    client, _ = api
    assert client.get(ZONES).status_code == 401


def test_zones_other_users_room_is_404(api):
    client, _ = api
    assert client.get(ZONES, headers=_auth(2)).status_code == 404


def test_zones_unknown_version_is_404(api):
    client, _ = api
    assert client.get("/fit/rooms/1/versions/999/zones", headers=_auth()).status_code == 404


def test_zones_default_to_unity_frame(api):
    client, _ = api
    response = client.get(ZONES, headers=_auth())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["coordinate_space"] == "unity"
    assert body["level"] == C.OK and body["issues"] == []

    # 침대(x 2.3~3.7)는 동쪽 벽까지 30cm라, 서쪽 옆면 65cm가 사용 공간이 된다.
    bed = _item(body, "bed-1")
    assert bed["level"] == C.OK and bed["rule"]["code"] == "use_space.bed"
    xs = sorted({round(p[0], 3) for p in bed["use_zone"]})
    assert xs == [pytest.approx(1.65), pytest.approx(2.3)]

    # 테이블 앞 75cm
    table = _item(body, "table-1")
    zs = sorted({round(p[1], 3) for p in table["use_zone"]})
    assert zs == [pytest.approx(0.65), pytest.approx(1.4)]

    # 서쪽 벽 문(폭 80cm): 문 폭만큼의 깊이
    door = body["doors"][0]
    assert door["identifier"] == "door-1"
    assert sorted({p[0] for p in door["swing_zone"]}) == [pytest.approx(0.0), pytest.approx(0.8)]
    assert sorted({p[1] for p in door["swing_zone"]}) == [pytest.approx(2.6), pytest.approx(3.4)]


def test_zones_in_ios_frame_are_shifted_to_world(api):
    client, _ = api
    unity = client.get(ZONES, headers=_auth()).json()
    ios = client.get(ZONES, params={"space": "ios"}, headers=_auth()).json()
    assert ios["coordinate_space"] == "ios"
    for u, w in zip(_item(unity, "bed-1")["use_zone"], _item(ios, "bed-1")["use_zone"]):
        assert w == pytest.approx([u[0] + OFFSET[0], u[1] + OFFSET[1]], abs=2e-3)


def test_zones_rejects_unknown_space(api):
    client, _ = api
    assert client.get(ZONES, params={"space": "world"}, headers=_auth()).status_code == 422


def test_zone_levels_match_the_judge():
    room = _scanned_room()
    zones = zones_problem(room)
    judged = judge_problem(room)
    by_id = {it["identifier"]: it for it in zones["items"]}

    # 실제 스캔 방: 침대와 책상만 주의, 나머지 사용 공간은 통과
    assert by_id["bed"]["level"] == C.CAUTION and by_id["bed"]["blocked_by"] == ["nightstand"]
    assert by_id["desk-long"]["level"] == C.CAUTION
    assert by_id["cabinet-a"]["level"] == by_id["cabinet-b"]["level"] == C.OK
    flagged = {it["items"][0] for it in judged["issues"] if it["code"].startswith("use_space.")}
    assert flagged == {k for k, v in by_id.items() if v["level"] != C.OK}
    assert zones["issues"] == judged["issues"] and zones["level"] == judged["level"]
