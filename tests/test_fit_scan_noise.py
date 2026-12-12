"""실제 스캔(방 1)에서 나온 오탐을 다시 만들어, 스캔 오차를 판정이 견디는지 확인한다.

가구 위치는 dev 서버의 방 1 원본 버전을 바닥 기준 좌표로 옮긴 값이다.
"""
from server.fit import criteria as C
from server.fit.judge import judge_problem
from tests.test_layout_scoring import _wall

WIDTH, DEPTH = 3.65, 3.36


def _box(id_, type_, x0, x1, z0, z1, height, front, **extra):
    return {
        "id": id_, "type": type_, "extent": [x1 - x0, z1 - z0, height],
        "pos": [(x0 + x1) / 2, (z0 + z1) / 2, height], "rotation_y_deg": 0.0, "front_vector_2d": front, **extra,
    }


def _scanned_room(items=None) -> dict:
    return {
        "room_metadata": {"dimensions": {"width": WIDTH, "depth": DEPTH, "height": 2.4}},
        "fixed_elements": [
            _wall("south", [WIDTH / 2, 0.0], [1.0, 0.0], WIDTH),
            _wall("north", [WIDTH / 2, DEPTH], [-1.0, 0.0], WIDTH),
            _wall("west", [0.0, DEPTH / 2], [0.0, -1.0], DEPTH),
            _wall("east", [WIDTH, DEPTH / 2], [0.0, 1.0], DEPTH),
        ],
        "movable_items": items if items is not None else [
            # 나란히 붙은 수납장 두 개: 스캔 오차로 옆으로 1.2cm 겹쳐 있다.
            _box("cabinet-a", "shelf", 1.418, 2.054, 0.148, 0.573, 1.277, [0.0, 1.0]),
            _box("cabinet-b", "shelf", 2.042, 2.482, 0.148, 0.424, 0.663, [0.0, 1.0]),
            # 벽에 붙은 침대. 반대쪽 옆면 머리맡 4cm 옆에 협탁이 있다.
            _box("bed", "bed", 0.002, 1.132, 1.226, 3.355, 0.613, [0.0, -1.0]),
            _box("nightstand", "shelf", 1.170, 1.842, 2.687, 3.310, 0.836, [0.0, -1.0]),
            # RoomPlan이 테이블 두 조각으로 나눈 L자 책상과, 안쪽 모서리에 밀어 넣은 의자.
            _box("desk-long", "table", 2.057, 3.643, 2.598, 3.355, 0.764, [0.0, -1.0]),
            _box("desk-short", "table", 2.055, 2.723, 2.016, 2.595, 0.764, [1.0, 0.0]),
            _box("chair", "chair", 2.567, 3.133, 2.354, 3.052, 1.091, [0.0, 1.0], pair_with="desk-long"),
            _box("shelf", "shelf", 3.302, 3.643, 1.238, 1.994, 1.113, [-1.0, 0.0]),
        ],
    }


def _by_item(result, item_id):
    return [it for it in result["issues"] if it["items"][0] == item_id]


def test_l_desk_pieces_are_one_desk_for_the_chair():
    result = judge_problem(_scanned_room())
    assert not [it for it in result["issues"] if it["code"] == C.COLLISION.code]


def test_desk_front_not_blocked_by_its_own_other_piece():
    issues = _by_item(judge_problem(_scanned_room()), "desk-long")
    # 책상 앞 일부만 책장에 막혀 있어 주의, 자기 다른 조각은 막는 가구가 아니다.
    assert [it["level"] for it in issues] == [C.CAUTION]
    assert "desk-short" not in issues[0]["items"]
    assert "shelf" in issues[0]["items"]


def test_side_overlap_within_tolerance_does_not_block_storage():
    result = judge_problem(_scanned_room())
    assert not _by_item(result, "cabinet-a")
    assert not _by_item(result, "cabinet-b")


def test_bed_side_partly_blocked_is_caution():
    issues = _by_item(judge_problem(_scanned_room()), "bed")
    assert len(issues) == 1
    assert issues[0]["level"] == C.CAUTION
    assert issues[0]["message"] == "침대 옆으로 들어가기 빠듯해요"
    assert "일부가 막혔어요" in issues[0]["detail"]
    assert issues[0]["items"] == ["bed", "nightstand"]


def test_bed_side_fully_blocked_is_still_fail():
    room = _scanned_room()
    items = [it for it in room["movable_items"] if it["id"] in {"bed"}]
    # 침대 옆면 전체를 따라 4cm 옆에 긴 수납장이 붙어 있다.
    items.append(_box("long-cabinet", "shelf", 1.170, 1.600, 1.226, 3.355, 0.8, [1.0, 0.0]))
    issues = _by_item(judge_problem(_scanned_room(items)), "bed")
    assert [it["level"] for it in issues] == [C.FAIL]


def test_tables_overlapping_past_tolerance_still_collide():
    items = [
        _box("t1", "table", 1.0, 2.0, 1.0, 1.6, 0.75, [0.0, -1.0]),
        _box("t2", "table", 1.9, 2.9, 1.0, 1.6, 0.75, [0.0, -1.0]),  # 10cm 겹침
    ]
    result = judge_problem(_scanned_room(items))
    assert [it["code"] for it in result["issues"]].count(C.COLLISION.code) == 1
