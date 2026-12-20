"""Run with python -m pytest -qs tests/test_fit_comparison.py to print the paired results."""
from copy import deepcopy

from server.fit.furniture_rules import ACTIONS, need_for
from server.fit.judge import judge_problem
from test_layout_scoring import _room, _wall


def compare(kind, mm, *, reversed_front=False, **product):
    # One piece against a wall. Only usage changes between the two calls.
    bed = kind == "bed"
    category = {"wardrobe": "closet", "desk": "table", "vanity": "table"}.get(
        kind, kind if kind in ("bed", "table", "sofa") else "shelf")
    w, d, h = {
        "bed": (1.5, 2., .5), "wardrobe": (1.2, .6, 2.),
        "sofa": (2., .85, .8), "table": (1.4, .8, .75),
    }.get(kind, (1.2, .6, .8))
    gap = mm / 1000
    x, y = (w + gap, 3.2) if bed else (3.6, d + gap)
    problem = _room()
    problem["room_metadata"]["dimensions"].update(width=x, depth=y)
    problem["fixed_elements"] = [
        _wall("south", [x/2, 0], [1., 0.], x), _wall("north", [x/2, y], [-1., 0.], x),
        _wall("west", [0, y/2], [0., -1.], y), _wall("east", [x, y/2], [0., 1.], y),
    ]
    problem["movable_items"] = [{
        "id": "target", "type": category, "extent": [w, d, h],
        "pos": [w/2 if bed else x/2, d/2 if reversed_front else y-d/2, h],
        "rotation_y_deg": 0., "front_vector_2d": [0., -1.],
    }]
    old = judge_problem(deepcopy(problem), "target")
    usage = dict(kind=kind, **product)
    problem["movable_items"][0]["usage"] = usage
    new = judge_problem(problem, "target")
    need = need_for(usage)
    print(need.action.id, mm, round(need.depth * 1000, 1), old["level"], new["level"])
    return need.action.id, old["level"], new["level"]


def test_same_layout():
    cases = [
        ("bed", 610, {}, "caution", "ok"),
        ("bed", 900, dict(opening="drawer", drawer_m=.5), "ok", "caution"),
        ("desk", 750, {}, "ok", "ok"),
        ("table", 850, {}, "ok", "caution"),
        ("wardrobe", 920, dict(opening="hinged", door_leaf_m=1.), "ok", "fail"),
        ("wardrobe", 850, dict(opening="sliding"), "caution", "ok"),
        ("dresser", 1000, dict(drawer_m=.35), "ok", "ok"),
        ("dresser", 1000, dict(drawer_m=.5), "ok", "caution"),
        ("bookshelf", 700, {}, "ok", "ok"),
        ("cabinet", 710, dict(opening="hinged", door_leaf_m=.45), "ok", "caution"),
        ("sofa", 350, {}, "ok", "caution"),
        ("vanity", 650, {}, "caution", "ok"),
    ]
    seen = set()
    for kind, gap, product, old, new in cases:
        action, before, after = compare(kind, gap, **product)
        seen.add(action)
        assert (before, after) == (old, new), action
    assert seen == {a.id for a in ACTIONS}


def test_table_boundary():
    for mm in (799, 800, 850, 884, 885, 914, 915):
        assert compare("table", mm)[2] == ("ok" if mm >= 885 else "caution")


def test_drawer_facing_wall_should_fail():
    assert compare("dresser", 1200, reversed_front=True, drawer_m=.5)[2] == "fail"
