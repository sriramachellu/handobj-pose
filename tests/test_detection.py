"""Tests for the detection module."""

import numpy as np
import pytest

from src.detection.detector import Detection


class TestDetection:
    def test_center(self):
        det = Detection(
            class_id=0, class_name="box", confidence=0.9,
            bbox=np.array([10, 20, 110, 120], dtype=np.float32),
        )
        cx, cy = det.center
        assert cx == pytest.approx(60.0)
        assert cy == pytest.approx(70.0)

    def test_area(self):
        det = Detection(
            class_id=0, class_name="box", confidence=0.9,
            bbox=np.array([0, 0, 100, 50], dtype=np.float32),
        )
        assert det.area == pytest.approx(5000.0)

    def test_zero_area(self):
        det = Detection(
            class_id=0, class_name="box", confidence=0.5,
            bbox=np.array([50, 50, 50, 50], dtype=np.float32),
        )
        assert det.area == 0.0

    def test_mask_storage(self):
        mask = np.ones((480, 640), dtype=np.uint8)
        det = Detection(
            class_id=1, class_name="can", confidence=0.85,
            bbox=np.array([0, 0, 100, 100], dtype=np.float32),
            mask=mask,
        )
        assert det.mask is not None
        assert det.mask.shape == (480, 640)
