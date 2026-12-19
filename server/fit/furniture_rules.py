"""가구 종류와 동작으로 바로 고르는 사용 공간 기준.

앱이 가구에 `usage`(종류, 여닫는 방식, 서랍·문 치수)를 보낸 경우에만 쓴다.
보내지 않은 가구는 지금까지의 역할별 기준(criteria.USE_SPACE)으로 판정한다.

필요한 깊이
- 서랍: 사람 공간 + 실제 서랍이 나오는 길이
- 여닫이문: 사람 공간과 문짝 폭 중 큰 값 (같은 바닥을 쓰므로 더하지 않는다)
- 서랍 길이를 모르면: 열린 서랍이 이미 포함된 원전의 전체 구간을 대표값으로 쓴다 (더하지 않는다)

어느 쪽을 보나
- 서랍·문·앉는 자리가 한쪽에만 있는 가구: 앞면만. 뒤가 넓어도 쓸 수 없다.
- 식탁은 앞이 따로 없어 앞뒤 중 나은 쪽, 침대는 양옆 중 나은 쪽.

수치는 모두 원전에서 확인한 값이며, 여기서 임의로 만들지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Kind = Literal["bed", "desk", "table", "wardrobe", "dresser", "bookshelf", "cabinet", "sofa", "vanity"]
Opening = Literal["hinged", "sliding", "drawer"]

KIND_NAMES: dict[str, str] = {
    "bed": "침대",
    "desk": "책상",
    "table": "식탁",
    "wardrobe": "옷장",
    "dresser": "서랍장",
    "bookshelf": "책장",
    "cabinet": "수납장",
    "sofa": "소파",
    "vanity": "화장대",
}

_HD = "Human Dimension & Interior Space"
_LH = "LH 주택평면계획기준 연구 그림 6-39"
_BORROWED = "비슷한 동작의 기준을 빌려 씀"


class FurnitureUsage(BaseModel):
    """앱이 가구마다 보내는 값. 모르는 값은 빼고 보낸다."""

    model_config = ConfigDict(extra="forbid")

    kind: Kind
    opening: Opening | None = None
    drawer_m: float | None = Field(default=None, gt=0, le=1.5, allow_inf_nan=False)
    door_leaf_m: float | None = Field(default=None, gt=0, le=1.5, allow_inf_nan=False)


def parse_usage(value: Any) -> dict[str, Any]:
    """Validate a `usage` object from the app. Raises ValueError with a message for the app developer."""
    try:
        return FurnitureUsage.model_validate(value).model_dump(exclude_none=True)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(["usage", *(str(p) for p in error["loc"])])
        raise ValueError(f"{where} 값을 확인해 주세요: {error['msg']}") from exc


@dataclass(frozen=True)
class Action:
    """One way a piece is used. Depths are in metres, measured from the face of the piece."""

    id: str
    kind: str
    title: str
    side: str                       # "front"(앞면만), "front_or_back"(앞뒤 중 나은 쪽), "long_side"(양옆 중 나은 쪽)
    label: str
    body: float                     # 사람이 쓰는 깊이
    source: str
    short: str                      # 좁을 때 문장
    opening: Opening | None = None  # 이 방식일 때만 해당
    blocked: str | None = None      # 서랍·문이 다 안 열릴 때 문장
    adds_drawer: bool = False
    sweeps_door: bool = False
    whole: float | None = None      # 서랍 길이를 모를 때 쓰는 전체 구간


ACTIONS: tuple[Action, ...] = (
    Action("bed_side", "bed", "옆으로 드나들고 침구 정리", "long_side", "침대 옆", 0.6,
           "Neufert PDF 255쪽", "침대 옆으로 드나들기 좁아요"),
    Action("bed_drawer", "bed", "쪼그려 침대 밑 서랍 쓰기", "long_side", "침대 옆", 0.6604,
           f"{_HD} PDF 155쪽 G, 157쪽 N·O ({_BORROWED})", "침대 밑 서랍을 열고 물건을 꺼내기 좁아요",
           opening="drawer", blocked="침대 밑 서랍이 끝까지 안 열려요", adds_drawer=True, whole=1.1684),
    Action("desk_sit", "desk", "의자에 앉기", "front", "책상 앞", 0.75, _LH, "책상에 앉기 좁아요"),
    Action("table_sit", "table", "의자를 빼고 앉기", "front_or_back", "식탁 앞", 0.9144,
           f"{_HD} PDF 150쪽", "의자를 빼고 앉기 좁아요"),
    Action("wardrobe_hinged", "wardrobe", "문 열고 옷 꺼내기", "front", "옷장 앞", 0.9, _LH,
           "옷장 문을 열고 옷을 꺼내기 좁아요",
           opening="hinged", blocked="옷장 문이 끝까지 안 열려요", sweeps_door=True),
    Action("wardrobe_sliding", "wardrobe", "옷 고르고 꺼내기", "front", "옷장 앞", 0.8636,
           f"{_HD} PDF 160쪽 F ({_BORROWED})", "옷을 고르고 꺼내기 좁아요", opening="sliding"),
    Action("dresser_crouch", "dresser", "쪼그려 아래 서랍 쓰기", "front", "서랍장 앞", 0.6604,
           f"{_HD} PDF 157쪽 N·O", "아래 서랍을 열고 물건을 꺼내기 좁아요",
           blocked="서랍이 끝까지 안 열려요", adds_drawer=True, whole=1.0668),
    Action("bookshelf", "bookshelf", "책 넣고 빼기", "front", "책장 앞", 0.7, _LH, "책을 꺼내기 좁아요"),
    Action("cabinet_hinged", "cabinet", "문 열고 물건 꺼내기", "front", "수납장 앞", 0.762,
           f"{_HD} PDF 141쪽 E", "수납장 문을 열고 물건을 꺼내기 좁아요",
           opening="hinged", blocked="수납장 문이 끝까지 안 열려요", sweeps_door=True),
    Action("sofa_sit", "sofa", "앉아서 다리 두기", "front", "소파 앞", 0.4064,
           f"{_HD} PDF 140쪽 D", "소파에 앉아 다리를 두기 좁아요"),
    Action("vanity_sit", "vanity", "앉아서 화장하기", "front", "화장대 앞", 0.6096,
           f"{_HD} PDF 157쪽 A", "화장대에 앉기 좁아요"),
)

# 여닫는 방식을 모르면 더 넓게 필요한 여닫이로 보고, 앱에는 확인이 필요하다고 알린다.
_ASSUMED_OPENING = {"wardrobe": "hinged", "cabinet": "hinged"}


@dataclass(frozen=True)
class Need:
    """What one piece needs, with the product's own sizes applied."""

    action: Action
    depth: float
    opens: float | None   # 서랍·문이 실제로 차지하는 깊이 (모르면 None)
    estimated: bool       # 제품 치수를 몰라 대표값으로 계산


def need_for(usage: dict[str, Any]) -> Need | None:
    """The most demanding action of the piece, or None when no rule covers it."""
    kind = usage["kind"]
    opening = usage.get("opening") or _ASSUMED_OPENING.get(kind)
    needs = []
    for action in ACTIONS:
        if action.kind != kind or action.opening not in (None, opening):
            continue
        if action.adds_drawer:
            drawer = usage.get("drawer_m")
            depth = action.whole if drawer is None else action.body + drawer
            needs.append(Need(action, depth, drawer, drawer is None))
        elif action.sweeps_door:
            leaf = usage.get("door_leaf_m")
            needs.append(Need(action, max(action.body, leaf or 0.0), leaf, leaf is None or "opening" not in usage))
        else:
            needs.append(Need(action, action.body, None, False))
    return max(needs, key=lambda n: n.depth, default=None)


def missing_inputs(usage: dict[str, Any]) -> list[tuple[str | None, str]]:
    """(field, message) the app should ask the user about. field is None when no rule covers the piece."""
    kind, name = usage["kind"], KIND_NAMES[usage["kind"]]
    need = need_for(usage)
    if need is None:
        return [(None, f"이 {name}에 맞는 확인 기준이 없어요")]
    missing: list[tuple[str | None, str]] = []
    if kind in _ASSUMED_OPENING and "opening" not in usage:
        missing.append(("opening", f"{name} 문이 여닫이인지 미닫이인지 알려주세요"))
    if need.action.adds_drawer and need.opens is None:
        missing.append(("drawer_m", "서랍이 얼마나 나오는지 알려주세요"))
    if need.action.sweeps_door and need.opens is None:
        missing.append(("door_leaf_m", "문짝 하나의 폭을 알려주세요"))
    return missing
