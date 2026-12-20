"""가구 종류(usage)로 고르는 사용 공간 기준 (server/fit/furniture_rules.py)."""
import math

import pytest

from server.fit.furniture_rules import ACTIONS, KIND_NAMES, missing_inputs, need_for, parse_usage
from test_fit_check import _auth, _new_box, api  # noqa: F401

CHECK = "/fit/rooms/1/check"


def _box(usage=None, z=2.6, depth=0.4, space="ios", **extra):
    """침대(z 0~2.0)와 북쪽 벽(z 3.6) 사이에 놓은 상자. z=2.6이면 앞 40cm, 뒤 80cm가 빈다."""
    box = {**_new_box(3.0, z, space), "dimensions": [0.8, 1.0, depth], **extra}
    if usage is not None:
        box["usage"] = usage
    return box


def _check(client, box, key="ios_objects"):
    payload = {"version_id": 10, key: [box], "focus_identifier": "new-1"}
    response = client.post(CHECK, json=payload, headers=_auth())
    assert response.status_code == 200, response.text
    return response.json()


# ── 필요한 깊이 ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("usage, depth, estimated", [
    ({"kind": "dresser", "drawer_m": 0.35}, 1.0104, False),
    ({"kind": "dresser", "drawer_m": 0.5}, 1.1604, False),
    ({"kind": "dresser"}, 1.0668, True),                       # 서랍이 포함된 구간이라 더하지 않는다
    ({"kind": "wardrobe", "opening": "hinged", "door_leaf_m": 0.45}, 0.9, False),
    ({"kind": "wardrobe", "opening": "hinged", "door_leaf_m": 1.0}, 1.0, False),
    ({"kind": "wardrobe", "opening": "sliding"}, 0.8636, False),
    ({"kind": "wardrobe"}, 0.9, True),
    ({"kind": "bookshelf"}, 0.7, False),
    ({"kind": "bed"}, 0.6, False),
    ({"kind": "bed", "opening": "drawer", "drawer_m": 0.5}, 1.1604, False),
])
def test_needed_depth(usage, depth, estimated):
    need = need_for(usage)
    assert need.depth == pytest.approx(depth) and need.estimated is estimated


def test_every_kind_has_a_rule_and_a_source():
    assert {a.kind for a in ACTIONS} == set(KIND_NAMES)
    assert len({a.id for a in ACTIONS}) == len(ACTIONS)
    assert all(a.source and a.short for a in ACTIONS)


def test_missing_inputs_name_the_field_to_ask():
    fields = lambda usage: [field for field, _ in missing_inputs(usage)]
    assert fields({"kind": "dresser"}) == ["drawer_m"]
    assert fields({"kind": "wardrobe"}) == ["opening", "door_leaf_m"]
    assert fields({"kind": "wardrobe", "opening": "sliding"}) == []
    assert fields({"kind": "cabinet", "opening": "sliding"}) == [None]
    assert fields({"kind": "sofa"}) == []


@pytest.mark.parametrize("usage", [
    "dresser", {}, {"kind": "piano"}, {"kind": "dresser", "drawer_m": 45}, {"kind": "dresser", "drawer_m": 0},
    {"kind": "dresser", "drawer_mm": 450},
])
def test_bad_usage_is_rejected(usage):
    with pytest.raises(ValueError):
        parse_usage(usage)


# ── API ───────────────────────────────────────────────────────────────────────

def test_same_box_is_judged_by_its_kind(api):  # noqa: F811
    client, _ = api
    shelf = _check(client, _box({"kind": "bookshelf"}))
    assert shelf["level"] == "ok" and shelf["missing"] == []

    dresser = _check(client, _box({"kind": "dresser", "drawer_m": 0.45}))
    assert dresser["level"] == "caution"
    assert dresser["message"] == "아래 서랍을 열고 물건을 꺼내기 좁아요"
    issue = dresser["issues"][0]
    assert issue["rule"]["code"] == "use_space.dresser_crouch" and not issue["rule"]["estimated"]
    assert issue["detail"] == "서랍장 앞 공간 80cm (기준 111cm)"


@pytest.mark.parametrize("space, key", [("ios", "ios_objects"), ("unity", "objects")])
def test_only_the_front_counts_for_one_sided_pieces(api, space, key):  # noqa: F811
    client, _ = api
    turned = {"rotation": [0.0, math.pi, 0.0]}  # 앞이 침대 쪽(40cm), 뒤가 넓은 쪽(80cm)
    check = lambda usage, **extra: _check(client, _box(usage, space=space, **extra), key=key)

    assert check({"kind": "bookshelf"})["level"] == "ok"
    shelf = check({"kind": "bookshelf"}, **turned)
    assert shelf["level"] == "caution" and shelf["issues"][0]["detail"] == "책장 앞 공간 40cm (기준 70cm)"
    dresser = check({"kind": "dresser", "drawer_m": 0.45}, **turned)
    assert dresser["level"] == "fail" and dresser["message"] == "서랍이 끝까지 안 열려요"


def test_pieces_without_a_known_front_keep_the_better_side(api):  # noqa: F811
    client, _ = api
    turned = {"rotation": [0.0, math.pi, 0.0]}
    for usage in (None, {"kind": "table"}):
        assert _check(client, _box(usage, z=2.45))["level"] == "ok"
        assert _check(client, _box(usage, z=2.45, **turned))["level"] == "ok"
    assert {a.kind for a in ACTIONS if a.side == "front"} == {
        "desk", "wardrobe", "dresser", "bookshelf", "cabinet", "sofa", "vanity"}


def test_drawer_that_cannot_open_is_fail(api):  # noqa: F811
    client, _ = api
    body = _check(client, _box({"kind": "dresser", "drawer_m": 0.5}, z=2.8, depth=1.0))  # 앞뒤 30cm
    assert body["level"] == "fail" and body["message"] == "서랍이 끝까지 안 열려요"


def test_depth_is_not_rounded_down_to_5cm(api):  # noqa: F811
    client, _ = api
    # 뒤 112cm: 5cm 단위로 내리면 110cm가 되지만 기준 111cm를 넘는다.
    body = _check(client, _box({"kind": "dresser", "drawer_m": 0.45}, z=2.28))
    assert body["level"] == "ok", body
    # 3cm 안쪽의 부족은 측정 오차로 본다 (기준 116cm).
    assert _check(client, _box({"kind": "dresser", "drawer_m": 0.5}, z=2.25))["level"] == "ok"
    assert _check(client, _box({"kind": "dresser", "drawer_m": 0.5}, z=2.30))["level"] == "caution"


def test_unknown_drawer_is_estimated_and_asked(api):  # noqa: F811
    client, _ = api
    body = _check(client, _box({"kind": "dresser"}))
    assert body["issues"][0]["rule"]["estimated"] and "대표값" in body["issues"][0]["detail"]
    assert body["missing"] == [
        {"identifier": "new-1", "field": "drawer_m", "message": "서랍이 얼마나 나오는지 알려주세요"}
    ]


def test_without_usage_nothing_changes(api):  # noqa: F811
    client, _ = api
    body = _check(client, _box())
    assert body["level"] == "ok" and body["missing"] == []


def test_scanned_piece_can_be_given_a_kind(api):  # noqa: F811
    client, _ = api
    # 스캔한 테이블을 식탁으로 알려준다: 앞 95cm는 통과, 80cm는 부족 (기준 91cm).
    box = {**_new_box(1.0, 1.8), "usage": {"kind": "bookshelf"}}
    table = {"identifier": "table-1", "usage": {"kind": "table"}}
    payload = {"version_id": 10, "ios_objects": [box, table]}
    body = client.post(CHECK, json=payload, headers=_auth()).json()
    assert not any(i["code"].startswith("use_space.table") for i in body["issues"])
    box["center"][2] -= 0.15
    body = client.post(CHECK, json=payload, headers=_auth()).json()
    assert [i["message"] for i in body["issues"] if i["code"] == "use_space.table_sit"] == ["의자를 빼고 앉기 좁아요"]


def test_unity_objects_accept_usage(api):  # noqa: F811
    client, _ = api
    body = _check(client, _box({"kind": "dresser", "drawer_m": 0.45}, space="unity"), key="objects")
    assert body["coordinate_space"] == "unity" and body["issues"][0]["code"] == "use_space.dresser_crouch"


def test_bad_usage_is_400(api):  # noqa: F811
    client, _ = api
    payload = {"version_id": 10, "ios_objects": [_box({"kind": "piano"})]}
    response = client.post(CHECK, json=payload, headers=_auth())
    assert response.status_code == 400 and "usage.kind" in response.json()["detail"]


def test_suggest_uses_the_kind(api):  # noqa: F811
    client, _ = api
    payload = {"version_id": 10, "focus_identifier": "new-1",
               "ios_objects": [_box({"kind": "dresser", "drawer_m": 0.45})]}
    body = client.post("/fit/rooms/1/suggest", json=payload, headers=_auth()).json()
    assert body["before"]["message"] == "아래 서랍을 열고 물건을 꺼내기 좁아요"
    assert body["places"] and all(p["after"]["level"] == "ok" for p in body["places"])


@pytest.mark.parametrize("space, key", [("ios", "ios_objects"), ("unity", "objects")])
def test_suggest_turns_a_piece_that_faces_the_wrong_way(api, space, key):  # noqa: F811
    client, _ = api
    box = _box({"kind": "dresser", "drawer_m": 0.35}, z=2.28, space=space, rotation=[0.0, math.pi, 0.0])
    payload = {"version_id": 10, "focus_identifier": "new-1", key: [box]}
    body = client.post("/fit/rooms/1/suggest", json=payload, headers=_auth()).json()
    assert body["before"]["level"] == "fail"
    place = body["places"][0]
    assert place["message"] == "180° 돌려 놓으면 들어가요"
    # 침대를 옮기는 안도 있지만, 대표 문장은 더 쉬운 쪽을 알려준다.
    assert body["suggestions"] and body["verdict"] == "move_others"
    assert body["message"] == place["message"]
    assert place["distance_m"] == 0 and place["turn_deg"] == 180 and place["offset"] == [0.0, 0.0]
    after = _check(client, {**box, "center": place["center"], "rotation": place["rotation"]}, key=key)
    assert after["level"] == "ok"
    # 앞이 정해지지 않은 가구에는 제자리에서 돌리는 안을 내지 않는다.
    box["usage"] = {"kind": "table"}
    body = client.post("/fit/rooms/1/suggest", json=payload, headers=_auth()).json()
    assert all(p["distance_m"] > 0.5 for p in body["places"])


def test_zone_is_drawn_on_the_front():
    """VR 바닥 영역도 앞면에 그린다."""
    import copy

    from server.api.v1.endpoints.rooms_edit import _patch_objects
    from server.fit.frames import build_frames
    from server.fit.service import BaseLayouts, zones_layout
    from test_fit_check import _roomplan

    original = _roomplan()
    for yaw, side in ((0.0, 1), (math.pi, -1)):
        box = _box({"kind": "bookshelf"}, rotation=[0.0, yaw, 0.0])
        layout = _patch_objects(copy.deepcopy(original), [box], "iOS", "roomplan")
        zones = zones_layout(BaseLayouts(ios=layout, frame=original, frames=build_frames(layout, original)), "ios")
        zone = next(i for i in zones["items"] if i["identifier"] == "new-1")["use_zone"]
        assert (sum(p[1] for p in zone) / len(zone) - box["center"][2]) * side > 0.2


def test_saved_usage_survives_both_frames():
    """저장된 배치에도 남아, VR 영역(zones)이 같은 기준을 쓴다."""
    import copy

    from server.api.v1.endpoints.rooms_edit import _patch_objects
    from server.fit.frames import build_frames
    from server.fit.service import BaseLayouts, zones_layout
    from server.services.transform.unity_roomplan import denormalize_roomplan_from_unity, normalize_roomplan_for_unity
    from test_fit_check import _roomplan

    usage = {"kind": "dresser", "drawer_m": 0.45}
    original = _roomplan()
    saved = _patch_objects(copy.deepcopy(original), [_box(usage)], "iOS", "roomplan")
    layout = denormalize_roomplan_from_unity(normalize_roomplan_for_unity(saved))
    zones = zones_layout(BaseLayouts(ios=layout, frame=original, frames=build_frames(layout, original)), "ios")
    item = next(i for i in zones["items"] if i["identifier"] == "new-1")
    assert item["name"] == "서랍장" and item["level"] == "caution"
    assert item["rule"]["value_m"] == pytest.approx(1.11, abs=1e-3)

    cleared = _patch_objects(saved, [{"identifier": "new-1", "usage": None}], "iOS", "roomplan")
    assert "usage" not in next(o for o in cleared["objects"] if o["identifier"] == "new-1")
