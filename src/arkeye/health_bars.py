"""Faction evidence from horizontal health and skill-energy bars."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from arkeye.detector import Detection

BoundingBox = tuple[int, int, int, int]


BarKind = Literal["enemy", "friendly", "device"]


@dataclass(frozen=True, slots=True)
class HealthBarEvidence:
    kind: BarKind
    bbox: BoundingBox
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bbox
        return x + width / 2.0, y + height / 2.0


@dataclass(frozen=True, slots=True)
class _Bar:
    color: str
    bbox: BoundingBox

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bbox
        return x + width / 2.0, y + height / 2.0


class HealthBarDetector:
    """Detect red enemy bars and paired friendly health/energy bars."""

    def __init__(self, *, max_bar_width: int = 180) -> None:
        self.max_bar_width = max_bar_width

    @staticmethod
    def _color_masks(frame: NDArray[np.uint8]) -> dict[str, NDArray[np.uint8]]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 120, 110), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 110), (179, 255, 255))
        return {
            "red": red,
            "blue": cv2.inRange(hsv, (85, 55, 110), (105, 255, 255)),
            "green": cv2.inRange(hsv, (35, 55, 90), (84, 255, 255)),
            "yellow": cv2.inRange(hsv, (11, 80, 110), (34, 255, 255)),
        }

    def _bars(self, frame: NDArray[np.uint8]) -> list[_Bar]:
        bars = []
        for color, mask in self._color_masks(frame).items():
            horizontal_open = 9 if color == "red" else 3
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_open, 2)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for label in range(1, count):
                x, y, width, height, area = (int(value) for value in stats[label])
                minimum_width = 40 if color == "red" else 12
                if not minimum_width <= width <= self.max_bar_width or not 2 <= height <= 14:
                    continue
                if width / height < 4.0 or area / (width * height) < 0.40:
                    continue
                bars.append(_Bar(color=color, bbox=(x, y, width, height)))
        return bars

    @staticmethod
    def _paired(health: _Bar, energy: _Bar) -> bool:
        hx, hy, hw, hh = health.bbox
        ex, ey, ew, eh = energy.bbox
        overlap = max(0, min(hx + hw, ex + ew) - max(hx, ex))
        if overlap / min(hw, ew) < 0.55 or min(hw, ew) / max(hw, ew) < 0.20:
            return False
        return abs((hy + hh / 2) - (ey + eh / 2)) <= 14.0

    @staticmethod
    def _union(first: BoundingBox, second: BoundingBox) -> BoundingBox:
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        left, top = min(ax, bx), min(ay, by)
        right, bottom = max(ax + aw, bx + bw), max(ay + ah, by + bh)
        return left, top, right - left, bottom - top

    def detect(self, frame: NDArray[np.uint8]) -> tuple[HealthBarEvidence, ...]:
        bars = self._bars(frame)
        evidence = [HealthBarEvidence("enemy", bar.bbox, 0.80) for bar in bars if bar.color == "red"]
        green_bars = [bar for bar in bars if bar.color == "green"]
        paired_green: set[int] = set()
        health_bars = [bar for bar in bars if bar.color in {"blue", "yellow"}]
        for health in health_bars:
            candidates = [
                (index, energy)
                for index, energy in enumerate(green_bars)
                if index not in paired_green and self._paired(health, energy)
            ]
            if not candidates:
                continue
            index, energy = min(
                candidates,
                key=lambda item: abs(health.center[1] - item[1].center[1]) + abs(health.center[0] - item[1].center[0]) * 0.1,
            )
            paired_green.add(index)
            evidence.append(HealthBarEvidence("friendly", self._union(health.bbox, energy.bbox), 0.95))
        for index, energy in enumerate(green_bars):
            if index not in paired_green:
                evidence.append(HealthBarEvidence("device", energy.bbox, 0.75))
        return tuple(evidence)

    @staticmethod
    def _candidate_cost(
        detection: Detection,
        item: HealthBarEvidence,
    ) -> float | None:
        foot_x, foot_y = detection.foot_point
        _, _, width, _ = detection.bbox
        horizontal_limit = max(70.0, width * 0.8)
        bar_x, bar_y = item.center
        horizontal = abs(bar_x - foot_x)
        vertical = bar_y - foot_y
        if horizontal > horizontal_limit or not -45.0 <= vertical <= 65.0:
            return None
        if item.kind == "friendly" and detection.enemy_id not in {"unknown", "friendly"} and not detection.possible_friendly:
            return None
        if item.kind == "enemy" and detection.enemy_id == "friendly":
            return None
        distance = horizontal + abs(vertical) * 0.5 - item.confidence * 30.0
        recognized_bonus = 60.0 if detection.enemy_id != "unknown" else 0.0
        return distance - recognized_bonus - detection.confidence * 20.0

    @classmethod
    def match(
        cls,
        foot_point: tuple[float, float],
        bbox: BoundingBox,
        evidence: Sequence[HealthBarEvidence],
    ) -> HealthBarEvidence | None:
        """Associate a unit with a nearby bar below its feet, never across the board."""

        probe = SimpleNamespace(foot_point=foot_point, bbox=bbox, enemy_id="unknown", confidence=0.0, possible_friendly=False)
        candidates = []
        for item in evidence:
            cost = cls._candidate_cost(probe, item)
            if cost is not None:
                candidates.append((cost, item))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def assign(
        self,
        detections: Sequence[Detection],
        evidence: Sequence[HealthBarEvidence],
    ) -> dict[int, HealthBarEvidence]:
        """Assign each bar to at most one candidate, preferring closer recognized targets."""

        if not detections or not evidence:
            return {}
        invalid = 1_000_000.0
        costs = np.full((len(evidence), len(detections)), invalid, dtype=np.float64)
        for row, item in enumerate(evidence):
            for column, detection in enumerate(detections):
                cost = self._candidate_cost(detection, item)
                if cost is not None:
                    costs[row, column] = cost
        rows, columns = linear_sum_assignment(costs)
        return {
            int(column): evidence[int(row)]
            for row, column in zip(rows, columns, strict=True)
            if costs[row, column] < invalid
        }
