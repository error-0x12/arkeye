from __future__ import annotations

import cv2
import numpy as np
import pytest

from arkeye.assets import BattleTemplate, TemplateLibrary
from arkeye.detector import BattlefieldDetector, Detection, TemplateClassifier
from arkeye.weighted_fusion import (
    HogLinearSvmClassifier,
    MapEvidenceScorer,
    WeightedClassScore,
    WeightedFusion,
)


def make_template(enemy_id: str, *, vertical: bool) -> BattleTemplate:
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    if vertical:
        cv2.rectangle(image, (24, 4), (40, 60), (40, 40, 220, 255), -1)
    else:
        cv2.rectangle(image, (4, 24), (60, 40), (40, 220, 40, 255), -1)
    return BattleTemplate.from_bgra(enemy_id, image, source="game_sprite", name=enemy_id)


def make_detector(templates: list[BattleTemplate]) -> BattlefieldDetector:
    return BattlefieldDetector(
        np.zeros((64, 64, 3), dtype=np.uint8),
        TemplateClassifier(TemplateLibrary(templates)),
        min_area=20,
    )


def test_hog_linear_svm_positive_scores_follow_class_direction() -> None:
    vertical = make_template("vertical", vertical=True)
    horizontal = make_template("horizontal", vertical=False)
    classifier = HogLinearSvmClassifier(TemplateLibrary([vertical, horizontal]))

    scores = classifier.scores(vertical.image, vertical.alpha)

    assert scores["vertical"] > 0.8
    assert scores["vertical"] > scores["horizontal"]
    assert max(scores, key=scores.get) == "vertical"


def test_template_classifier_exposes_each_unmodified_class_score() -> None:
    vertical = make_template("vertical", vertical=True)
    horizontal = make_template("horizontal", vertical=False)
    classifier = TemplateClassifier(TemplateLibrary([vertical, horizontal]))

    scores = classifier.score_by_enemy(vertical.image, vertical.alpha)

    assert set(scores) == {"vertical", "horizontal"}
    assert scores["vertical"].confidence == pytest.approx(1.0)
    assert classifier.classify(vertical.image, vertical.alpha).confidence == pytest.approx(1.0)


def test_map_score_uses_legal_route_and_earliest_spawn() -> None:
    routes = (
        np.asarray([[10, 20], [100, 20]], dtype=np.float32),
        np.asarray([[10, 80], [100, 80]], dtype=np.float32),
    )
    scorer = MapEvidenceScorer(
        routes,
        class_route_indices={"a": (0,), "b": (1,)},
        earliest_spawn_times={"a": 10.0, "b": 10.0},
        route_earliest_times={0: 10.0, 1: 10.0},
        deployable_mask=None,
        path_tolerance=5.0,
    )

    assert scorer.score("a", (50, 20), 7.0) == 0.0
    assert scorer.score("a", (50, 20), 12.0) == pytest.approx(1.0)
    assert scorer.score("b", (50, 20), 12.0) == pytest.approx(0.0, abs=1e-12)
    assert scorer.score("missing", (50, 20), 12.0) == 0.0


def test_shared_route_and_deployable_tile_scores() -> None:
    route = np.asarray([[10, 20], [100, 20]], dtype=np.float32)
    deployable = np.zeros((100, 120), dtype=np.uint8)
    deployable[40:60, 40:60] = 255
    scorer = MapEvidenceScorer(
        (route,),
        class_route_indices={"a": (0,), "b": (0,)},
        earliest_spawn_times={"a": 10.0, "b": 10.0},
        route_earliest_times={0: 10.0},
        deployable_mask=deployable,
        path_tolerance=5.0,
    )

    assert scorer.score("a", (50, 20), 12.0) == scorer.score("b", (50, 20), 12.0)
    assert scorer.score("friendly", (50, 50), 0.0) == 1.0
    assert scorer.score("friendly", (100, 90), 0.0) < 0.05


def test_weighted_total_is_exactly_point_three_point_three_point_four() -> None:
    score = WeightedClassScore("a", hog_svm=0.8, map=0.5, image=0.9)

    assert score.total == pytest.approx(0.3 * 0.8 + 0.3 * 0.5 + 0.4 * 0.9)


class StubHog:
    enemy_ids = ("vertical", "horizontal")

    def scores(self, image, mask, *, allowed_enemy_ids=None):
        del image, mask
        return {enemy_id: 0.1 for enemy_id in self.enemy_ids if enemy_id in set(allowed_enemy_ids or self.enemy_ids)}


class StubMap:
    def score(self, enemy_id, foot_point, stage_time):
        del enemy_id, foot_point, stage_time
        return 0.0


def test_low_fused_score_stays_unknown_but_keeps_candidate() -> None:
    vertical = make_template("vertical", vertical=True)
    horizontal = make_template("horizontal", vertical=False)
    detector = make_detector([vertical, horizontal])
    fusion = WeightedFusion(detector, StubHog(), StubMap())
    detection = Detection(
        bbox=(0, 0, 64, 64),
        foot_point=(32, 63),
        enemy_id="vertical",
        confidence=1.0,
        template_name="vertical",
    )

    result = fusion.fuse((detection,), vertical.image, vertical.alpha, 20.0)[0]

    assert result.enemy_id == "unknown"
    assert result.candidate_enemy_id == "vertical"
    assert result.confidence == pytest.approx(0.43)
    assert result.template_name is None


def test_friendly_units_bypass_enemy_fusion_without_being_reclassified() -> None:
    vertical = make_template("vertical", vertical=True)
    horizontal = make_template("horizontal", vertical=False)
    friendly = make_template("friendly", vertical=True)
    detector = make_detector([vertical, horizontal, friendly])
    hog = StubHog()
    hog.enemy_ids = ("vertical", "horizontal", "friendly")
    fusion = WeightedFusion(detector, hog, StubMap())
    detection = Detection(
        bbox=(0, 0, 64, 64),
        foot_point=(32, 63),
        enemy_id="friendly",
        confidence=0.9,
        template_name=None,
        faction_evidence="friendly",
    )

    assert fusion._allowed_classes(detection) == ("vertical", "horizontal")
    possible = Detection(
        detection.bbox,
        detection.foot_point,
        "unknown",
        0.7,
        None,
        possible_friendly=True,
    )
    fused = fusion.fuse((detection, possible), friendly.image, friendly.alpha, 20.0)
    assert fused == (detection, possible)
    assert fused[0] is detection and fused[1] is possible
    enemy = Detection(
        detection.bbox,
        detection.foot_point,
        "unknown",
        0.5,
        None,
        faction_evidence="enemy",
    )
    assert fusion._allowed_classes(enemy) == ("vertical", "horizontal")
