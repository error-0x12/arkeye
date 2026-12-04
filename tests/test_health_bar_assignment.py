from __future__ import annotations

from arkeye.detector import Detection
from arkeye.health_bars import HealthBarDetector, HealthBarEvidence


def candidate(x: float, enemy_id: str, *, possible_friendly: bool = False) -> Detection:
    return Detection(
        (round(x - 40), 20, 80, 80),
        (x, 90),
        enemy_id,
        0.9,
        "recognized" if enemy_id != "unknown" else None,
        possible_friendly=possible_friendly,
    )


def test_bar_has_only_one_candidate_and_updates_to_recognized_target() -> None:
    detector = HealthBarDetector()
    evidence = [HealthBarEvidence("friendly", (100, 100, 100, 10), 0.95)]

    first = detector.assign(
        [candidate(150, "unknown"), candidate(190, "friendly", possible_friendly=True)],
        evidence,
    )
    second = detector.assign(
        [
            candidate(150, "unknown"),
            candidate(190, "friendly", possible_friendly=True),
            candidate(140, "friendly", possible_friendly=True),
        ],
        evidence,
    )

    assert set(first) == {1}
    assert set(second) == {2}


def test_enemy_bar_cannot_bind_confirmed_friendly() -> None:
    detector = HealthBarDetector()
    evidence = [HealthBarEvidence("enemy", (100, 100, 100, 10), 0.8)]
    detections = [candidate(150, "friendly", possible_friendly=True), candidate(170, "unknown")]

    assert set(detector.assign(detections, evidence)) == {1}
