"""최소 이동 제안: 새 가구 자리는 그대로 두고 다른 가구를 가장 적게 옮기는 안."""
import copy
import time

import pytest

from server.fit import criteria as C
from server.fit.judge import judge_problem
from server.fit.suggest import DEADLINE_S, suggest_problem
from tests.test_fit_check import OFFSET, _auth, _new_box, api  # noqa: F401  (api는 pytest fixture)
from tests.test_fit_scan_noise import _box, _scanned_room

SUGGEST = "/fit/rooms/1/suggest"


def _body(x, z, space="ios", focus="new-1"):
    key = "objects" if space == "unity" else "ios_objects"
    return {"version_id": 10, key: [_new_box(x, z, space)], "focus_identifier": focus}


def test_suggest_needs_login(api):
    client, _ = api
    assert client.post(SUGGEST, json=_body(2.0, 1.0)).status_code == 401


def test_suggest_other_users_room_is_404(api):
    client, _ = api
    assert client.post(SUGGEST, json=_body(2.0, 1.0), headers=_auth(2)).status_code == 404


def test_suggest_needs_the_new_piece(api):
    client, _ = api
    body = _body(2.0, 1.0)
    del body["focus_identifier"]
    assert client.post(SUGGEST, json=body, headers=_auth()).status_code == 422
    assert client.post(SUGGEST, json=_body(2.0, 1.0, focus="ghost"), headers=_auth()).status_code == 400


def test_free_spot_fits_without_moves(api):
    client, _ = api
    body = client.post(SUGGEST, json=_body(1.0, 2.0), headers=_auth()).json()
    assert body["verdict"] == "fits" and body["suggestions"] == [] and body["places"] == []
    assert body["before"]["level"] == C.OK


def test_piece_on_bed_moves_only_the_bed(api):
    client, _ = api
    response = client.post(SUGGEST, json=_body(2.0, 1.0, "unity"), headers=_auth())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verdict"] == "move_others" and body["coordinate_space"] == "unity"
    assert body["before"]["level"] == C.FAIL and body["before"]["message"] == "침대와 겹쳐요"

    best = body["suggestions"][0]
    assert best["after"]["level"] == C.OK
    assert [m["identifier"] for m in best["moves"]] == ["bed-1"]
    assert body["message"] == best["message"] == f"침대를 {round(best['moves'][0]['distance_m'] * 100)}cm 옮기면 들어가요"
    # Unity 좌표는 이 방에서 방 좌표와 같다: 옮긴 중심 = 원래 중심 + offset
    move = best["moves"][0]
    assert move["center"] == pytest.approx([3.0 + move["offset"][0], 0.25, 1.0 + move["offset"][1]], abs=1e-3)
    assert move["rotation"] is not None and move["carried"] is False
    # 초록이 되는 안이 먼저, 그다음 이동 거리 순
    oks = [s for s in body["suggestions"] if s["after"]["level"] == C.OK]
    assert [s["moves"][0]["distance_m"] for s in oks] == sorted(s["moves"][0]["distance_m"] for s in oks)


def test_ios_request_gets_world_centers(api):
    client, _ = api
    unity = client.post(SUGGEST, json=_body(2.0, 1.0, "unity"), headers=_auth()).json()
    ios = client.post(SUGGEST, json=_body(2.0, 1.0), headers=_auth()).json()
    assert ios["coordinate_space"] == "ios"
    u, w = unity["suggestions"][0]["moves"][0], ios["suggestions"][0]["moves"][0]
    assert w["offset"] == pytest.approx(u["offset"], abs=1e-3)
    assert w["center"] == pytest.approx([u["center"][0] + OFFSET[0], 0.25, u["center"][2] + OFFSET[1]], abs=2e-3)


def test_blocking_the_door_cannot_be_fixed_by_moving_others(api):
    client, _ = api
    body = client.post(SUGGEST, json=_body(0.4, 3.0), headers=_auth()).json()
    assert body["verdict"] == "no_fit" and body["suggestions"] == []
    assert body["before"]["message"] == "문이 끝까지 열리지 않아요"


def _with_new_shelf(x0, x1, z0, z1):
    room = _scanned_room()
    room["movable_items"].append(_box("new-1", "shelf", x0, x1, z0, z1, 1.0, [0.0, 1.0]))
    return room


def _apply(problem, moves):
    moved = copy.deepcopy(problem)
    by_id = {f["id"]: f for f in moved["movable_items"]}
    for move in moves:
        pos = by_id[move["identifier"]]["pos"]
        pos[0] += move["offset"][0]
        pos[1] += move["offset"][1]
    return moved


def test_real_scan_room_suggestions_hold_when_applied():
    # 실제 스캔 방: 남쪽 벽 수납장 앞에 새 책장을 겹쳐 놓는다.
    room = _with_new_shelf(1.6, 2.4, 0.4, 0.8)
    started = time.perf_counter()
    result = suggest_problem(copy.deepcopy(room), "new-1")
    assert time.perf_counter() - started < DEADLINE_S
    assert result["before"]["level"] == C.FAIL
    assert result["verdict"] == "move_others" and result["suggestions"]
    assert [m["identifier"] for m in result["suggestions"][0]["moves"]] == ["cabinet-a"]

    before_elsewhere = {
        (it["code"], it["items"][0]) for it in result["before"]["issues"] if not it["involves_focus"]
    }
    for suggestion in result["suggestions"]:
        assert "new-1" not in [m["identifier"] for m in suggestion["moves"]]
        # 제안대로 옮겨서 다시 판정하면 같은 결과가 나온다.
        again = judge_problem(_apply(room, suggestion["moves"]), "new-1")
        assert again["level"] == suggestion["after"]["level"]
        # 방의 다른 곳에 원래 없던 문제를 만들지 않는다.
        elsewhere = {(it["code"], it["items"][0]) for it in again["issues"] if not it["involves_focus"]}
        assert elsewhere <= before_elsewhere


def test_boxed_in_neighbour_is_no_fit():
    # 협탁은 침대·책상·벽에 둘러싸여 있어 어느 쪽으로도 밀 수 없다.
    result = suggest_problem(_with_new_shelf(1.15, 1.95, 2.45, 2.85), "new-1")
    assert result["before"]["level"] == C.FAIL
    assert result["verdict"] == "no_fit" and result["suggestions"] == []


@pytest.mark.parametrize("space", ["ios", "unity"])
def test_door_spot_offers_other_places_that_pass_the_check(api, space):
    client, _ = api
    body = client.post(SUGGEST, json=_body(0.4, 3.0, space), headers=_auth()).json()
    assert body["verdict"] == "no_fit" and body["message"] == "여기는 안 되지만 다른 자리에는 들어가요"
    places = body["places"]
    assert 1 <= len(places) <= 3
    assert [p["distance_m"] for p in places] == sorted(p["distance_m"] for p in places)
    assert any(p["turn_deg"] for p in places)  # 돌려 놓는 자리도 찾는다
    key = "objects" if space == "unity" else "ios_objects"
    for place in places:
        assert place["after"]["level"] == C.OK
        # 받은 center·rotation을 그대로 즉시 판정에 보내면 초록이 나온다.
        box = _new_box(0.0, 0.0, space)
        box["center"], box["rotation"] = place["center"], place["rotation"]
        check = client.post(
            "/fit/rooms/1/check", json={"version_id": 10, key: [box], "focus_identifier": "new-1"}, headers=_auth()
        ).json()
        assert check["level"] == C.OK, (place, check)


def test_real_scan_room_places_hold_when_applied():
    room = _with_new_shelf(2.9, 3.3, 1.0, 1.8)
    result = suggest_problem(copy.deepcopy(room), "new-1")
    assert result["places"]
    for place in result["places"]:
        moved = copy.deepcopy(room)
        shelf = next(f for f in moved["movable_items"] if f["id"] == "new-1")
        shelf["pos"][0] += place["offset"][0]
        shelf["pos"][1] += place["offset"][1]
        shelf["rotation_y_deg"] += place["turn_deg"]
        again = judge_problem(moved, "new-1")
        assert again["level"] == C.OK
