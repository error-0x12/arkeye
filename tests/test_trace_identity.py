from __future__ import annotations

import numpy as np

from arkeye.detector import Detection
from arkeye.motion import RouteSpeedFilter
from arkeye.slot_tracking import StageSlotTracker


def detection(x: float) -> Detection:
    return Detection((round(x - 30), 450, 60, 100), (x, 549), "enemy_1007_slime", 0.9, "test")


def test_trace_uses_real_slot_id_after_bbox_smoothing() -> None:
    tracker = StageSlotTracker(
        expected_counts={"enemy_1007_slime": 1},
        spawn_bbox=(1200, 350, 550, 400),
        despawn_x=700,
    )
    route = np.asarray([[1700, 500], [600, 500]], dtype=np.int32)
    motion = RouteSpeedFilter(tracker, (route,), frame_diagonal=2000.0, pixels_per_tile=100.0)
    frames = []
    motion.trace_hook = frames.append

    for index, x in enumerate((1500.0, 1498.0, 1490.0)):
        current = detection(x)
        motion._trace_frame = {}
        motion.update((current,), index / 30)

    motion._trace_frame = {"promoted": [{"detection": motion._trace_detection(current)}]}
    motion._emit_trace(None, motion.snapshots())

    accepted = [item for frame in frames for item in frame.get("accepted", [])]
    assert len(accepted) == 2
    assert {item["slot_track_id"] for item in accepted} == {1}
    assert all("_identity" not in item for item in accepted)
    promoted = frames[-1]["promoted"][0]
    assert promoted["slot_track_id"] == 1
    assert "_identity" not in promoted["detection"]
