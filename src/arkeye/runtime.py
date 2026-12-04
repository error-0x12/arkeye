"""Shared construction of the validated 0-1 recognition pipeline."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from arkeye.assets import TemplateLibrary
from arkeye.board import BoardCalibration
from arkeye.capture import Frame, VideoSource
from arkeye.detector import BattlefieldDetector, TemplateClassifier
from arkeye.gate import detect_pause_button
from arkeye.health_bars import HealthBarDetector
from arkeye.hud import HUDRenderer, TrackJsonlWriter
from arkeye.motion import RouteSpeedFilter
from arkeye.operators import load_operator_metadata
from arkeye.optical_flow import LKFlowAssistant
from arkeye.pipeline import BattlefieldPipeline
from arkeye.routes import build_deployable_mask, build_route_mask, build_ui_mask, route_frame_points
from arkeye.slot_tracking import StageSlotTracker
from arkeye.timeline import build_stage_timeline
from arkeye.timeline_tracking import RouteTimeline, TimelinePrimaryTracker, load_enemy_move_speeds
from arkeye.ui_panels import UIPanelDetector
from arkeye.weighted_fusion import HogLinearSvmClassifier, MapEvidenceScorer, WeightedFusion


@dataclass(frozen=True, slots=True)
class RuntimeComponents:
    pipeline: BattlefieldPipeline
    level: Mapping[str, Any]
    route_lines: tuple[np.ndarray | None, ...]
    calibration: BoardCalibration


def read_video_background(path: str, timestamp: float = 8.0) -> np.ndarray:
    with VideoSource(path) as source:
        for frame in source:
            if frame.timestamp >= timestamp:
                return frame.data.copy()
    raise ValueError(f"Video ends before the empty-board timestamp {timestamp}")


def read_stable_video_background_frame(
    path: str,
    start_timestamp: float = 8.0,
    end_timestamp: float = 20.0,
    sample_interval: float = 0.5,
) -> Frame:
    """Choose a background frame with no unit on the board.

    A background that contains a deployed operator or a standing enemy makes that
    unit permanently invisible to background subtraction, and an animated piece of
    scenery (shadows, decoration) keeps producing phantom foreground. So the frame
    has to be both temporally stable and empty: the pause button is visible (the
    battle is running, the board is fully drawn) while the health-bar detector sees
    no enemy bar, no friendly health/energy pair and no device bar, i.e. neither
    side has anything on the field.
    """

    if start_timestamp < 0 or end_timestamp <= start_timestamp or sample_interval <= 0:
        raise ValueError("Invalid stable-background time range")
    samples: list[tuple[Frame, np.ndarray, bool]] = []
    next_sample = start_timestamp
    with VideoSource(path) as source:
        for frame in source:
            if frame.timestamp < start_timestamp:
                continue
            if frame.timestamp > end_timestamp:
                break
            if frame.timestamp + 1e-6 < next_sample:
                continue
            gray = cv2.cvtColor(frame.data, cv2.COLOR_BGR2GRAY)
            thumbnail = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
            samples.append((frame, thumbnail, detect_pause_button(frame.data)))
            next_sample = start_timestamp + len(samples) * sample_interval
    if not samples:
        raise ValueError(f"Video has no background candidates after {start_timestamp}")

    scored = []
    for index, (frame, gray, pause_visible) in enumerate(samples):
        if not pause_visible:
            continue
        differences = []
        if index > 0:
            differences.append(float(np.mean(cv2.absdiff(gray, samples[index - 1][1]))))
        if index + 1 < len(samples):
            differences.append(float(np.mean(cv2.absdiff(gray, samples[index + 1][1]))))
        if differences:
            scored.append((float(np.mean(differences)), frame.timestamp, index))
    # 找不到暂停键可见的帧时退回第一个采样点（合成视频、未进入战斗的录像等）
    selected = min(scored)[2] if scored else 0
    anchor = samples[selected][0]

    prepared = read_empty_video_background(path, anchor.timestamp)
    chosen, data = _cross_check_empty_frame(samples, prepared, anchor_timestamp=anchor.timestamp)
    return Frame(
        timestamp=chosen.timestamp,
        index=chosen.index,
        data=data,
    )


def _cross_check_empty_frame(
    samples: Sequence[tuple[Frame, np.ndarray, bool]],
    prepared: np.ndarray,
    *,
    anchor_timestamp: float,
    empty_diff_threshold: float = 1.5,
) -> tuple[Frame, np.ndarray]:
    """交叉验证候选帧和预制背景：差分为空就用这一帧，否则用预制背景。

    只看血条并不可靠（地图上的色块会被当成条）。这里直接量「这一帧和干净底板
    差多少」：差异足够小说明场上确实没有单位，采用这一帧当背景；差异大说明
    画面里有东西，就回退到预制的中位数背景（不会把单位拍进背景里）。
    """

    border = prepared.shape[0] // 20
    # 预制背景本身就是由采样时刻附近的帧合成出来的，所以候选帧必须和它拉开距离，
    # 否则选中的一定是构成预制背景的那几帧，等于没做交叉验证。
    best: tuple[float, int] | None = None
    for index, (frame, _thumb, pause_visible) in enumerate(samples):
        if not pause_visible:
            continue
        if len(samples) > 3 and abs(frame.timestamp - anchor_timestamp) < 1.0:
            continue
        # 只比较战场区域，避开顶部状态条和底部卡片
        region = slice(border, prepared.shape[0] - prepared.shape[0] // 5)
        difference = float(
            np.mean(cv2.absdiff(frame.data[region], prepared[region]))
        )
        if best is None or difference < best[0]:
            best = (difference, index)

    if best is None:
        return samples[0][0], prepared
    difference, index = best
    if difference <= empty_diff_threshold:
        return samples[index][0], samples[index][0].data.copy()
    return samples[index][0], prepared


def read_empty_video_background(path: str, timestamp: float, window: int = 15) -> np.ndarray:
    """按时间中位数合成空场背景。

    单帧背景会把当时在场的单位一起拍进去：拍进去的干员/敌人此后永远不会被
    前景差分检出，而会动的装饰（阴影、贴图动画）又会一直被当成新目标。
    取目标时刻前后 `window` 帧的逐像素中位数，任何会移动的东西都会被中位数
    抹掉，只有真正固定的场景留下来。
    """

    frames: list[np.ndarray] = []
    with VideoSource(path) as source:
        for frame in source:
            if frame.timestamp < timestamp - window / 30.0:
                continue
            if frame.timestamp > timestamp + window / 30.0:
                break
            frames.append(frame.data)
    if not frames:
        raise ValueError(f"Video has no frames around {timestamp} for a background sample")
    return _median_background(frames)


def _median_background(frames: list[np.ndarray]) -> np.ndarray:
    """逐像素取中位数。只在部分帧出现的物体（单位、技能特效）会被抹掉。"""

    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def read_stable_video_background(path: str, start_timestamp: float = 8.0) -> np.ndarray:
    return read_stable_video_background_frame(path, start_timestamp).data.copy()


def _make_weighted_fusion(
    detector: BattlefieldDetector,
    timeline: Any,
    route_lines: tuple[np.ndarray | None, ...],
    level: Mapping[str, Any],
    calibration: BoardCalibration,
    background: np.ndarray,
) -> WeightedFusion:
    frame_diagonal = float(np.hypot(background.shape[1], background.shape[0]))
    map_scorer = MapEvidenceScorer(
        route_lines,
        class_route_indices=timeline.class_route_indices,
        earliest_spawn_times=timeline.earliest_spawn_times,
        route_earliest_times=timeline.route_earliest_times,
        deployable_mask=build_deployable_mask(level, calibration, background.shape),
        path_tolerance=frame_diagonal * 0.03,
    )
    hog_classifier = HogLinearSvmClassifier(
        detector.classifier.library,
        allowed_enemy_ids=detector.allowed_enemy_ids,
    )
    return WeightedFusion(
        detector,
        hog_classifier,
        map_scorer,
        confidence_threshold=detector.confidence_threshold,
        class_confidence_thresholds=detector.class_confidence_thresholds,
    )


def _make_ui_panel_detector(enabled: bool) -> UIPanelDetector | None:
    """形态 + OCR 的 UI 面板判定；OCR 引擎只在真正启用时加载。"""

    if not enabled:
        return None
    from arkeye.stage_ocr import RapidOCREngine

    return UIPanelDetector(reader=RapidOCREngine().read)


def build_0_1_pipeline(
    background: np.ndarray,
    *,
    writer: TrackJsonlWriter | None = None,
    analysis_scale: float = 1.0,
    battle_origin_timestamp: float = 0.0,
    use_optical_flow: bool = False,
    use_health_bars: bool = False,
    timeline_primary: bool = False,
    weighted_fusion: bool = False,
    trace_logger=None,
    ui_panel_ocr: bool = False,
) -> RuntimeComponents:
    if timeline_primary:
        raise ValueError("Timeline-primary mode is currently validated only for 1-8")
    level = json.loads(Path(".cache/levels/obt/main/level_main_00-01.json").read_text(encoding="utf-8"))
    timeline = build_stage_timeline(level)
    calibration = BoardCalibration.load("configs/main_00-01.json")
    roi_mask = build_route_mask(level, calibration, background.shape, width_tiles=1.0)
    route_lines = route_frame_points(level, calibration)
    origin, x_unit, y_unit = calibration.map_points_to_frame([[0, 0], [1, 0], [0, 1]])
    pixels_per_tile = max(float(np.linalg.norm(x_unit - origin)), float(np.linalg.norm(y_unit - origin)))
    ui_panels = _make_ui_panel_detector(ui_panel_ocr)
    detector = BattlefieldDetector(
        background,
        TemplateClassifier(TemplateLibrary.load_manifest("assets/0_1/manifest.json")),
        ui_panels=ui_panels,
        roi_mask=roi_mask,
        allowed_enemy_ids=("enemy_1002_nsabr", "enemy_1007_slime", "friendly"),
        confidence_threshold=0.60,
        difference_threshold=35,
        min_area=500,
        blur_size=5,
        analysis_scale=analysis_scale,
        health_bars=HealthBarDetector() if use_health_bars else None,
    )
    slots = StageSlotTracker(
        expected_counts={"enemy_1007_slime": 10, "enemy_1002_nsabr": 1},
        spawn_bbox=(1200, 350, 550, 400),
        despawn_x=700,
        despawn_misses=240,
        spawn_class_windows=[(0.0, 39.5, "enemy_1007_slime"), (39.5, 60.0, "enemy_1002_nsabr")],
        typical_bbox_areas={"enemy_1007_slime": 10_000, "enemy_1002_nsabr": 15_000, "friendly": 20_000},
    )
    tracker = RouteSpeedFilter(
        slots,
        route_lines,
        frame_diagonal=float(np.hypot(background.shape[1], background.shape[0])),
        pixels_per_tile=pixels_per_tile,
    )
    pipeline = BattlefieldPipeline(
        detector,
        tracker,
        writer=writer,
        calibration=calibration,
        stage_name="0-1",
        flow_assistant=LKFlowAssistant() if use_optical_flow else None,
        weighted_fusion=(
            _make_weighted_fusion(detector, timeline, route_lines, level, calibration, background)
            if weighted_fusion
            else None
        ),
        trace_logger=trace_logger,
    )
    return RuntimeComponents(
        pipeline=pipeline,
        level=level,
        route_lines=route_lines,
        calibration=calibration,
    )


def build_1_8_pipeline(
    background: np.ndarray,
    *,
    writer: TrackJsonlWriter | None = None,
    analysis_scale: float = 1.0,
    battle_origin_timestamp: float = 0.0,
    use_optical_flow: bool = False,
    use_health_bars: bool = False,
    timeline_primary: bool = False,
    weighted_fusion: bool = False,
    trace_logger=None,
    ui_panel_ocr: bool = False,
) -> RuntimeComponents:
    level = json.loads(Path(".cache/levels/obt/main/level_main_01-08.json").read_text(encoding="utf-8"))
    timeline = build_stage_timeline(level)
    calibration = BoardCalibration.load("configs/main_01-08.json")
    roi_mask = build_route_mask(level, calibration, background.shape, width_tiles=1.0)
    route_lines = route_frame_points(level, calibration)
    origin, x_unit, y_unit = calibration.map_points_to_frame([[0, 0], [1, 0], [0, 1]])
    pixels_per_tile = max(float(np.linalg.norm(x_unit - origin)), float(np.linalg.norm(y_unit - origin)))
    enemy_counts = timeline.expected_counts
    ui_config = json.loads(Path("configs/main_01-08_ui_mask.json").read_text(encoding="utf-8"))
    ui_panels = _make_ui_panel_detector(ui_panel_ocr)
    detector = BattlefieldDetector(
        background,
        TemplateClassifier(TemplateLibrary.load_manifest("assets/1_8/manifest.json")),
        roi_mask=roi_mask,
        deployable_mask=build_deployable_mask(level, calibration, background.shape),
        ui_mask=build_ui_mask(background.shape, ui_config),
        allowed_enemy_ids=(*enemy_counts, "friendly"),
        confidence_threshold=0.65,
        class_confidence_thresholds={"friendly": 0.82},
        difference_threshold=25,
        min_area=800,
        blur_size=5,
        analysis_scale=analysis_scale,
        health_bars=HealthBarDetector() if use_health_bars else None,
        ui_panels=ui_panels,
    )
    slots = StageSlotTracker(
        expected_counts=enemy_counts,
        spawn_bbox=(1400, 150, 450, 650),
        despawn_x=350,
        despawn_misses=45,
        typical_bbox_areas={
            "enemy_1007_slime": 10_000,
            "enemy_1007_slime_2": 12_000,
            "enemy_1000_gopro_2": 20_000,
            "enemy_1002_nsabr": 16_000,
            "enemy_1502_crowns": 18_000,
            "enemy_1005_yokai": 14_000,
            "enemy_1011_wizard": 18_000,
            "enemy_1029_shdsbr": 18_000,
            "friendly": 25_000,
        },
        friendly_limit=8,
        class_confirmation_hits=2,
        class_confirmation_by_id={"friendly": 5},
        earliest_spawn_times=timeline.earliest_spawn_times,
        battle_origin_timestamp=battle_origin_timestamp,
    )
    tracker = RouteSpeedFilter(
        slots,
        route_lines,
        frame_diagonal=float(np.hypot(background.shape[1], background.shape[0])),
        pixels_per_tile=pixels_per_tile,
        class_route_indices=timeline.class_route_indices,
        earliest_spawn_times=timeline.earliest_spawn_times,
        route_earliest_times=timeline.route_earliest_times,
        spawn_events=timeline.events,
        battle_origin_timestamp=battle_origin_timestamp,
    )
    if timeline_primary:
        database = json.loads(Path(".cache/levels/enemydata/enemy_database.json").read_text(encoding="utf-8"))
        projected_routes = tuple(
            RouteTimeline.from_mapping(route, calibration) if route.get("motionMode") in {"WALK", "FLY"} else None
            for route in level.get("routes") or []
        )
        tracker = TimelinePrimaryTracker(
            visual_tracker=tracker,
            routes=projected_routes,
            spawn_events=timeline.events,
            enemy_move_speeds=load_enemy_move_speeds(database),
            typical_bbox_areas=slots.typical_bbox_areas,
            pixels_per_tile=pixels_per_tile,
            battle_origin_timestamp=battle_origin_timestamp,
        )
    pipeline = BattlefieldPipeline(
        detector,
        tracker,
        hud=HUDRenderer(operator_names=load_operator_metadata("assets/1_8/operators.json")),
        writer=writer,
        calibration=calibration,
        stage_name="1-8",
        flow_assistant=LKFlowAssistant() if use_optical_flow else None,
        weighted_fusion=(
            _make_weighted_fusion(detector, timeline, route_lines, level, calibration, background)
            if weighted_fusion
            else None
        ),
        trace_logger=trace_logger,
    )
    return RuntimeComponents(
        pipeline=pipeline,
        level=level,
        route_lines=route_lines,
        calibration=calibration,
    )


def build_stage_pipeline(
    stage_id: str,
    background: np.ndarray,
    *,
    writer: TrackJsonlWriter | None = None,
    analysis_scale: float = 1.0,
    battle_origin_timestamp: float = 0.0,
    use_optical_flow: bool = False,
    use_health_bars: bool = False,
    timeline_primary: bool = False,
    weighted_fusion: bool = False,
    trace_logger=None,
    ui_panel_ocr: bool = False,
) -> RuntimeComponents:
    builders = {
        "main_00-01": build_0_1_pipeline,
        "main_01-08": build_1_8_pipeline,
    }
    try:
        builder = builders[stage_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported stage: {stage_id}") from exc
    return builder(
        background,
        writer=writer,
        analysis_scale=analysis_scale,
        battle_origin_timestamp=battle_origin_timestamp,
        use_optical_flow=use_optical_flow,
        use_health_bars=use_health_bars,
        timeline_primary=timeline_primary,
        weighted_fusion=weighted_fusion,
        trace_logger=trace_logger,
        ui_panel_ocr=ui_panel_ocr,
    )
