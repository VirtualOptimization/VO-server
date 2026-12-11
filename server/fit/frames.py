"""앱 좌표(iOS RoomPlan / Unity) ↔ 판정 좌표(canonical) 변환.

canonical 좌표는 convert_roomplan_to_optimizer_payload()가 만드는 방 평면 좌표다:
RoomPlan 월드 (x, z)를 바닥 회전(floor_theta)만큼 돌린 뒤, 원본 스캔의 최소점을 (0, 0)으로 옮긴다.
Unity 좌표는 같은 회전에 바닥 기준 최소점만 다르게 옮긴 좌표다(normalize_roomplan_for_unity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from server.services.transform.roomplan import _rotated_2d_vertices
from server.services.transform.unity_roomplan import _floor_normalization_context

IOS = "ios"
UNITY = "unity"


@dataclass(frozen=True)
class Frames:
    theta: float          # 바닥 회전 (라디안)
    canonical_min: tuple[float, float]
    unity_min: tuple[float, float]

    def to_ios(self, point: list[float]) -> list[float]:
        """canonical (x, y) → RoomPlan 월드 [x, z]."""
        rx, rz = point[0] + self.canonical_min[0], point[1] + self.canonical_min[1]
        c, s = math.cos(self.theta), math.sin(self.theta)
        return [round(rx * c - rz * s, 3), round(rx * s + rz * c, 3)]

    def to_unity(self, point: list[float]) -> list[float]:
        """canonical (x, y) → Unity 정규화 좌표 [x, z]."""
        return [
            round(point[0] + self.canonical_min[0] - self.unity_min[0], 3),
            round(point[1] + self.canonical_min[1] - self.unity_min[1], 3),
        ]

    def convert(self, polygon: list[list[float]], space: str) -> list[list[float]]:
        to = self.to_unity if space == UNITY else self.to_ios
        return [to(p) for p in polygon]


def build_frames(ios_layout: dict[str, Any], frame_src: dict[str, Any]) -> Frames:
    floor_transform = ios_layout["floors"][0]["transform"]
    theta = math.atan2(floor_transform[0][2], floor_transform[0][0])
    elements = (
        frame_src.get("objects", []) + frame_src.get("doors", [])
        + frame_src.get("windows", []) + frame_src.get("walls", [])
    )
    points = [p for element in elements for p in _rotated_2d_vertices(element, theta)]
    canonical_min = (min(p[0] for p in points), min(p[1] for p in points))
    _, _, unity_min_x, unity_min_z = _floor_normalization_context(ios_layout)
    return Frames(theta, canonical_min, (unity_min_x, unity_min_z))
