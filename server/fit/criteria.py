"""판정 기준: 기준값, 출처, 사용자에게 보여 줄 문장을 한곳에서 관리한다.

기준값은 최적화·채점과 같은 값을 써야 하므로 workers/optimizer/scoring.py의
USE_CLEARANCE와 PLACEMENT_FEEDBACK_TOLERANCE_M을 그대로 가져온다.
"""
from __future__ import annotations

from dataclasses import dataclass

from server.fit.furniture_rules import ACTIONS, Action, Need
from workers.optimizer.scoring import PLACEMENT_FEEDBACK_TOLERANCE_M, USE_CLEARANCE

# 결과 단계: 빨강(안 돼요) / 노랑(불편해요) / 초록(괜찮아요)
FAIL = "fail"
CAUTION = "caution"
OK = "ok"
LEVEL_ORDER = {FAIL: 0, CAUTION: 1, OK: 2}

# 스캔 오차와 손으로 끌어 놓을 때의 오차는 위반으로 보지 않는다 (3cm).
TOLERANCE_M = PLACEMENT_FEEDBACK_TOLERANCE_M

LH_SOURCE = "LH 주택평면계획기준 연구 그림 6-39"


@dataclass(frozen=True)
class Criterion:
    code: str
    title: str
    source: str
    value_m: float | None = None
    estimated: bool = False   # 제품 치수를 몰라 대표값으로 계산한 기준


COLLISION = Criterion("collision", "가구끼리 겹치지 않아야 해요", "물리적 점유 영역 (허용 오차 3cm)", TOLERANCE_M)
OUT_OF_ROOM = Criterion("out_of_room", "가구가 벽 안에 있어야 해요", "물리적 점유 영역 (허용 오차 3cm)", TOLERANCE_M)
DOOR_SWING = Criterion("door_swing", "문이 열리는 자리가 비어 있어야 해요", "문 회전 영역 = 문 폭만큼의 깊이")

# 역할별 사용 공간: 역할 -> (기준, 빠듯할 때 문장, 아예 못 쓸 때 문장)
USE_SPACE: dict[str, tuple[Criterion, str, str]] = {}
_USE_MESSAGES = {
    "bed": ("침대 옆으로 들어가기 빠듯해요", "침대 옆으로 들어갈 수 없어요"),
    "single_bed": ("침대 옆으로 들어가기 빠듯해요", "침대 옆으로 들어갈 수 없어요"),
    "desk": ("의자를 빼고 앉기 빠듯해요", "의자를 빼고 앉을 수 없어요"),
    "table": ("테이블에 앉기 빠듯해요", "테이블에 앉을 수 없어요"),
    "wardrobe": ("옷장 문을 열기 빠듯해요", "옷장 문을 열 수 없어요"),
    "low_storage": ("수납장에서 물건을 꺼내기 빠듯해요", "수납장에서 물건을 꺼낼 수 없어요"),
}
for _role, (_side, _needed, _label) in USE_CLEARANCE.items():
    _tight, _blocked = _USE_MESSAGES[_role]
    USE_SPACE[_role] = (
        Criterion(f"use_space.{_role}", f"{_label} {round(_needed * 100)}cm 이상", LH_SOURCE, _needed),
        _tight,
        _blocked,
    )


def action_criterion(action: Action, need: Need | None = None) -> Criterion:
    """가구 종류별 기준. need를 주면 제품 치수를 넣어 계산한 깊이로 만든다."""
    depth = need.depth if need is not None else (action.whole or action.body)
    return Criterion(
        f"use_space.{action.id}", f"{action.label} {round(depth * 100)}cm 이상", action.source,
        round(depth, 3), need.estimated if need is not None else action.whole is not None,
    )


# 겹침 문장에 쓰는 가구 이름 (canonical type 기준)
TYPE_NAMES = {
    "bed": "침대",
    "table": "테이블",
    "desk": "책상",
    "chair": "의자",
    "sofa": "소파",
    "shelf": "수납장",
    "closet": "옷장",
    "television": "TV",
    "refrigerator": "냉장고",
}

OK_MESSAGE = "여기 괜찮아요"


def all_criteria() -> list[Criterion]:
    return [
        COLLISION, OUT_OF_ROOM, DOOR_SWING,
        *(c for c, _, _ in USE_SPACE.values()),
        *(action_criterion(a) for a in ACTIONS),
    ]


def josa(word: str, pair: str) -> str:
    """받침에 맞는 조사를 붙인다. pair는 "받침 있을 때/없을 때" 순서: "이/가", "과/와", "을/를"."""
    with_final, without_final = pair.split("/")
    last = word[-1] if word else ""
    has_final = "가" <= last <= "힣" and (ord(last) - ord("가")) % 28 != 0
    return word + (with_final if has_final else without_final)
