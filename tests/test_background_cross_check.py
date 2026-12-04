from __future__ import annotations

import numpy as np

from arkeye.capture import Frame
from arkeye.runtime import _cross_check_empty_frame


def samples_with_values(values: tuple[int, ...]):
    samples = []
    for index, value in enumerate(values):
        image = np.full((100, 100, 3), value, dtype=np.uint8)
        samples.append((Frame(image, float(index), index), np.zeros((4, 4), dtype=np.uint8), True))
    return samples


def test_cross_check_excludes_actual_anchor() -> None:
    prepared = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = samples_with_values((50, 20, 0, 20, 1))

    chosen, data = _cross_check_empty_frame(samples, prepared, anchor_timestamp=2.0)

    assert chosen.timestamp == 4.0
    assert np.array_equal(data, samples[4][0].data)


def test_cross_check_keeps_median_for_occupied_candidates() -> None:
    prepared = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = samples_with_values((50, 50, 50, 50, 50))

    _chosen, data = _cross_check_empty_frame(samples, prepared, anchor_timestamp=2.0)

    assert np.array_equal(data, prepared)
