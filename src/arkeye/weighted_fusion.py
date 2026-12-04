"""Experimental HOG + linear SVM, map, and template score fusion."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray

from arkeye.assets import TemplateLibrary
from arkeye.detector import BattlefieldDetector, Detection, TemplateMatch


@dataclass(frozen=True, slots=True)
class WeightedClassScore:
    enemy_id: str
    hog_svm: float
    map: float
    image: float
    template_name: str | None = None

    @property
    def total(self) -> float:
        return 0.3 * self.hog_svm + 0.3 * self.map + 0.4 * self.image


class HogLinearSvmClassifier:
    """One-vs-rest linear SVMs trained only from deterministic template augmentation."""

    def __init__(self, library: TemplateLibrary, *, allowed_enemy_ids: Iterable[str] | None = None) -> None:
        allowed = set(allowed_enemy_ids) if allowed_enemy_ids is not None else None
        self.enemy_ids = tuple(
            dict.fromkeys(
                template.enemy_id
                for template in library.templates
                if allowed is None or template.enemy_id in allowed
            )
        )
        if len(self.enemy_ids) < 2:
            raise ValueError("HOG linear SVM fusion requires at least two classes")
        self._hog = cv2.HOGDescriptor((64, 96), (16, 16), (8, 8), (8, 8), 9)
        templates = [
            template
            for template in library.templates
            if allowed is None or template.enemy_id in allowed
        ]
        features: list[NDArray[np.float32]] = []
        labels: list[str] = []
        for template in templates:
            for gain, flipped, offset_x in (
                (1.0, False, 0),
                (0.85, False, -2),
                (1.15, False, 2),
                (1.0, True, 0),
                (0.85, True, 2),
                (1.15, True, -2),
            ):
                image = template.image
                mask = template.alpha
                if flipped:
                    image = cv2.flip(image, 1)
                    mask = cv2.flip(mask, 1)
                image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                features.append(self._feature(image, mask, offset_x=offset_x))
                labels.append(template.enemy_id)
        self.training_features = np.vstack(features).astype(np.float32)
        self.training_labels = tuple(labels)
        self._models: dict[str, cv2.ml.SVM] = {}
        self._orientations: dict[str, float] = {}
        self._calibrations: dict[str, tuple[float, float]] = {}
        self._train()

    @staticmethod
    def _validate(image: NDArray[np.uint8], mask: NDArray[np.uint8]) -> None:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("HOG input must be a uint8 BGR image")
        if mask.shape != image.shape[:2]:
            raise ValueError("HOG mask must match its image")

    def _feature(
        self,
        image: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        *,
        offset_x: int = 0,
    ) -> NDArray[np.float32]:
        self._validate(image, mask)
        points = cv2.findNonZero((mask > 10).astype(np.uint8))
        canvas = np.zeros((96, 64, 3), dtype=np.uint8)
        if points is not None:
            x, y, width, height = cv2.boundingRect(points)
            cropped_image = image[y : y + height, x : x + width]
            cropped_mask = mask[y : y + height, x : x + width]
            scale = min(60.0 / width, 92.0 / height)
            fitted_width = max(1, round(width * scale))
            fitted_height = max(1, round(height * scale))
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            fitted_image = cv2.resize(cropped_image, (fitted_width, fitted_height), interpolation=interpolation)
            fitted_mask = cv2.resize(cropped_mask, (fitted_width, fitted_height), interpolation=cv2.INTER_NEAREST)
            left = int(np.clip((64 - fitted_width) // 2 + offset_x, 0, 64 - fitted_width))
            top = 96 - fitted_height
            target = canvas[top : top + fitted_height, left : left + fitted_width]
            foreground = fitted_mask > 10
            target[foreground] = fitted_image[foreground]
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        return self._hog.compute(gray).reshape(-1).astype(np.float32)

    def _train(self) -> None:
        labels = np.asarray(self.training_labels)
        for enemy_id in self.enemy_ids:
            binary_labels = np.where(labels == enemy_id, 1, -1).astype(np.int32).reshape(-1, 1)
            model = cv2.ml.SVM_create()
            model.setType(cv2.ml.SVM_C_SVC)
            model.setKernel(cv2.ml.SVM_LINEAR)
            model.setC(0.1)
            model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
            if not model.train(self.training_features, cv2.ml.ROW_SAMPLE, binary_labels):
                raise RuntimeError(f"Unable to train linear SVM for {enemy_id}")
            _, raw_output = model.predict(self.training_features, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            raw = raw_output.reshape(-1).astype(np.float64)
            positive = raw[binary_labels.reshape(-1) == 1]
            negative = raw[binary_labels.reshape(-1) == -1]
            # OpenCV's raw sign depends on its internal class ordering, not label value.
            orientation = 1.0 if float(positive.mean()) >= float(negative.mean()) else -1.0
            oriented = raw * orientation
            positive_mean = float(oriented[binary_labels.reshape(-1) == 1].mean())
            negative_mean = float(oriented[binary_labels.reshape(-1) == -1].mean())
            midpoint = (positive_mean + negative_mean) * 0.5
            temperature = max((positive_mean - negative_mean) * 0.25, 0.05)
            self._models[enemy_id] = model
            self._orientations[enemy_id] = orientation
            self._calibrations[enemy_id] = midpoint, temperature

    def scores(
        self,
        image: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        *,
        allowed_enemy_ids: Iterable[str] | None = None,
    ) -> dict[str, float]:
        feature = self._feature(image, mask).reshape(1, -1)
        allowed = set(allowed_enemy_ids) if allowed_enemy_ids is not None else set(self.enemy_ids)
        scores: dict[str, float] = {}
        for enemy_id in self.enemy_ids:
            if enemy_id not in allowed:
                continue
            _, raw_output = self._models[enemy_id].predict(feature, flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
            decision = float(raw_output[0, 0]) * self._orientations[enemy_id]
            midpoint, temperature = self._calibrations[enemy_id]
            scores[enemy_id] = float(1.0 / (1.0 + np.exp(-np.clip((decision - midpoint) / temperature, -30, 30))))
        return scores


class MapEvidenceScorer:
    """Score class-compatible route geometry, spawn time, and deployable tiles."""

    def __init__(
        self,
        route_lines: tuple[NDArray[np.float32], ...],
        *,
        class_route_indices: dict[str, tuple[int, ...]],
        earliest_spawn_times: dict[str, float],
        route_earliest_times: dict[int, float],
        deployable_mask: NDArray[np.uint8] | None,
        path_tolerance: float,
        spawn_time_tolerance: float = 2.0,
    ) -> None:
        if path_tolerance <= 0 or spawn_time_tolerance <= 0:
            raise ValueError("Map evidence tolerances must be positive")
        self.route_lines = route_lines
        self.class_route_indices = class_route_indices
        self.earliest_spawn_times = earliest_spawn_times
        self.route_earliest_times = route_earliest_times
        self.path_tolerance = path_tolerance
        self.spawn_time_tolerance = spawn_time_tolerance
        self.deployable_mask = deployable_mask
        self._deployable_distances = (
            cv2.distanceTransform((deployable_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
            if deployable_mask is not None
            else None
        )

    def _friendly_score(self, foot_point: tuple[float, float]) -> float:
        if self.deployable_mask is None or self._deployable_distances is None:
            return 1.0
        height, width = self.deployable_mask.shape
        x = min(width - 1, max(0, round(foot_point[0])))
        y = min(height - 1, max(0, round(foot_point[1])))
        if self.deployable_mask[y, x] > 0:
            return 1.0
        return float(np.exp(-float(self._deployable_distances[y, x]) / 12.0))

    def score(self, enemy_id: str, foot_point: tuple[float, float], stage_time: float) -> float:
        if enemy_id == "friendly":
            return self._friendly_score(foot_point)
        route_indices = self.class_route_indices.get(enemy_id, ())
        earliest = self.earliest_spawn_times.get(enemy_id)
        if not route_indices or earliest is None:
            return 0.0
        time_score = float(
            np.clip(0.5 + (stage_time - earliest) / (2.0 * self.spawn_time_tolerance), 0.0, 1.0)
        )
        if time_score <= 0:
            return 0.0
        active_routes = [
            self.route_lines[index]
            for index in route_indices
            if 0 <= index < len(self.route_lines)
            and self.route_lines[index] is not None
            and stage_time >= self.route_earliest_times.get(index, earliest) - self.spawn_time_tolerance
        ]
        if not active_routes:
            return 0.0
        x, y = (float(value) for value in foot_point)
        distance = min(abs(cv2.pointPolygonTest(route, (x, y), True)) for route in active_routes)
        route_score = float(np.exp(-0.5 * (distance / self.path_tolerance) ** 2))
        return route_score * time_score


class WeightedFusion:
    """Fuse independent per-class scores with fixed 0.3/0.3/0.4 weights."""

    def __init__(
        self,
        detector: BattlefieldDetector,
        hog_classifier: HogLinearSvmClassifier,
        map_scorer: MapEvidenceScorer,
        *,
        confidence_threshold: float = 0.65,
        class_confidence_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.detector = detector
        self.hog_classifier = hog_classifier
        self.map_scorer = map_scorer
        self.confidence_threshold = confidence_threshold
        self.class_confidence_thresholds = class_confidence_thresholds or {}
        self.trace_hook = None

    def score_classes(
        self,
        image: NDArray[np.uint8],
        silhouette: NDArray[np.uint8],
        foot_point: tuple[float, float],
        stage_time: float,
        *,
        allowed_enemy_ids: Iterable[str],
        image_matches: dict[str, TemplateMatch] | None = None,
    ) -> dict[str, WeightedClassScore]:
        allowed_set = set(allowed_enemy_ids)
        allowed = tuple(enemy_id for enemy_id in self.hog_classifier.enemy_ids if enemy_id in allowed_set)
        hog_scores = self.hog_classifier.scores(image, silhouette, allowed_enemy_ids=allowed)
        if image_matches is None:
            image_matches = self.detector.classifier.score_by_enemy(
                image,
                silhouette,
                allowed_enemy_ids=allowed,
            )
        result = {}
        for enemy_id in allowed:
            image_match = image_matches.get(enemy_id)
            result[enemy_id] = WeightedClassScore(
                enemy_id=enemy_id,
                hog_svm=hog_scores.get(enemy_id, 0.0),
                map=self.map_scorer.score(enemy_id, foot_point, stage_time),
                image=image_match.confidence if image_match else 0.0,
                template_name=image_match.template_name if image_match else None,
            )
        return result

    def _allowed_classes(self, detection: Detection) -> tuple[str, ...]:
        del detection
        allowed = set(self.detector.allowed_enemy_ids or self.hog_classifier.enemy_ids)
        allowed.discard("friendly")
        return tuple(enemy_id for enemy_id in self.hog_classifier.enemy_ids if enemy_id in allowed)

    def fuse(
        self,
        detections: tuple[Detection, ...],
        frame: NDArray[np.uint8],
        foreground_mask: NDArray[np.uint8] | None,
        stage_time: float,
    ) -> tuple[Detection, ...]:
        incoming = detections
        bypassed_ids = {
            id(detection)
            for detection in detections
            if detection.enemy_id == "friendly"
            or detection.candidate_enemy_id == "friendly"
            or detection.possible_friendly
            or detection.faction_evidence == "friendly"
        }
        enemy_detections = tuple(detection for detection in detections if id(detection) not in bypassed_ids)
        fused_enemies, details = self._fuse_impl(enemy_detections, frame, foreground_mask, stage_time)
        fused_iter = iter(fused_enemies)
        fused = tuple(
            detection if id(detection) in bypassed_ids else next(fused_iter)
            for detection in incoming
        )
        if self.trace_hook is not None:
            for item in incoming:
                if id(item) not in bypassed_ids:
                    continue
                x, y, w, h = item.bbox
                details.append(
                    {
                        "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                        "result": "friendly_bypass",
                        "reason": "友方候选绕过敌方加权融合，保留血条与图像证据",
                        "original_class": item.enemy_id,
                    }
                )
            self.trace_hook({"kind": "fused", "items": details})
        return fused

    def _fuse_impl(
        self,
        detections: tuple[Detection, ...],
        frame: NDArray[np.uint8],
        foreground_mask: NDArray[np.uint8] | None,
        stage_time: float,
    ) -> tuple[tuple[Detection, ...], list[dict]]:
        if not detections:
            return (), []
        scale = self.detector.analysis_scale
        analysis_frame = (
            cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            if scale != 1
            else frame
        )
        fused = []
        details: list[dict] = []
        for detection in detections:
            allowed = self._allowed_classes(detection)
            x, y, width, height = detection.bbox
            left = max(0, round(x * scale))
            top = max(0, round(y * scale))
            right = min(analysis_frame.shape[1], round((x + width) * scale))
            bottom = min(analysis_frame.shape[0], round((y + height) * scale))
            if not allowed or right <= left or bottom <= top:
                fused.append(replace(detection, enemy_id="unknown", template_name=None, candidate_enemy_id=None))
                details.append(
                    {
                        "bbox": [round(x, 1), round(y, 1), round(width, 1), round(height, 1)],
                        "result": "unknown",
                        "reason": "没有可用的敌方类别" if not allowed else "裁剪区域为空",
                        "classes": {},
                    }
                )
                continue
            image = analysis_frame[top:bottom, left:right]
            if foreground_mask is not None and foreground_mask.shape == analysis_frame.shape[:2]:
                silhouette = foreground_mask[top:bottom, left:right]
            else:
                silhouette = np.full(image.shape[:2], 255, dtype=np.uint8)
            scores = self.score_classes(
                image,
                silhouette,
                detection.foot_point,
                stage_time,
                allowed_enemy_ids=allowed,
                image_matches=detection.template_matches,
            )
            if not scores:
                fused.append(replace(detection, enemy_id="unknown", template_name=None, candidate_enemy_id=None))
                details.append(
                    {
                        "bbox": [round(x, 1), round(y, 1), round(width, 1), round(height, 1)],
                        "result": "unknown",
                        "reason": "所有类别均无分数",
                        "classes": {},
                    }
                )
                continue
            best = max(scores.values(), key=lambda score: score.total)
            threshold = self.class_confidence_thresholds.get(best.enemy_id, self.confidence_threshold)
            recognized = best.total >= threshold
            fused.append(
                replace(
                    detection,
                    enemy_id=best.enemy_id if recognized else "unknown",
                    confidence=best.total,
                    template_name=best.template_name if recognized else None,
                    possible_friendly=False,
                    candidate_enemy_id=best.enemy_id,
                    template_matches=None,
                )
            )
            details.append(
                {
                    "bbox": [round(x, 1), round(y, 1), round(width, 1), round(height, 1)],
                    "foot": [round(detection.foot_point[0], 1), round(detection.foot_point[1], 1)],
                    "result": best.enemy_id if recognized else "unknown",
                    "best_class": best.enemy_id,
                    "best_total": round(best.total, 3),
                    "threshold": round(threshold, 3),
                    "recognized": recognized,
                    "reason": (
                        f"最佳类别 {best.enemy_id} 加权总分 {best.total:.3f} 达到阈值 {threshold:.3f}"
                        if recognized
                        else f"最佳类别 {best.enemy_id} 加权总分 {best.total:.3f} 未达阈值 {threshold:.3f}，按未识别处理"
                    ),
                    "classes": {
                        enemy_id: {
                            "hog_svm": round(score.hog_svm, 3),
                            "map": round(score.map, 3),
                            "image": round(score.image, 3),
                            "total": round(score.total, 3),
                            "template": score.template_name,
                        }
                        for enemy_id, score in scores.items()
                    },
                }
            )
        return tuple(fused), details
