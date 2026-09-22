"""Tests for evaluation metrics."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.evaluation.metrics import ObjectPoseMetrics, HandPoseMetrics


class TestObjectPoseMetrics:
    def setup_method(self):
        self.metrics = ObjectPoseMetrics({"add_threshold": 0.1, "add_s_threshold": 0.1})
        np.random.seed(42)
        self.model_points = np.random.randn(100, 3) * 0.05

    def test_add_identical(self):
        R = np.eye(3)
        t = np.array([0, 0, 1.0])
        add = self.metrics.compute_add(self.model_points, R, t, R, t)
        assert add == pytest.approx(0.0, abs=1e-10)

    def test_add_s_identical(self):
        R = np.eye(3)
        t = np.array([0, 0, 1.0])
        add_s = self.metrics.compute_add_s(self.model_points, R, t, R, t)
        assert add_s == pytest.approx(0.0, abs=1e-10)

    def test_rotation_error_identity(self):
        err = self.metrics.compute_rotation_error(np.eye(3), np.eye(3))
        assert err == pytest.approx(0.0, abs=1e-10)

    def test_rotation_error_90deg(self):
        R = Rotation.from_euler("Z", 90, degrees=True).as_matrix()
        err = self.metrics.compute_rotation_error(R, np.eye(3))
        assert err == pytest.approx(90.0, abs=0.1)

    def test_translation_error(self):
        t_pred = np.array([1.0, 2.0, 3.0])
        t_gt = np.array([1.1, 2.0, 3.0])
        err = self.metrics.compute_translation_error(t_pred, t_gt)
        assert err == pytest.approx(0.1, abs=1e-6)

    def test_evaluate_single(self):
        result = self.metrics.evaluate_single(
            self.model_points,
            np.eye(3), np.zeros(3),
            np.eye(3), np.zeros(3),
            object_id=1,
        )
        assert result.add == pytest.approx(0.0, abs=1e-10)
        assert result.is_correct_add
        assert result.is_correct_add_s

    def test_evaluate_batch(self):
        results = []
        for _ in range(10):
            r = self.metrics.evaluate_single(
                self.model_points,
                np.eye(3), np.zeros(3),
                np.eye(3), np.zeros(3),
            )
            results.append(r)
        summary = self.metrics.evaluate_batch(results)
        assert summary["precision_add"] == 1.0
        assert summary["num_samples"] == 10

    def test_model_diameter(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        d = ObjectPoseMetrics.compute_model_diameter(points)
        assert d == pytest.approx(np.sqrt(2), abs=1e-6)


class TestHandPoseMetrics:
    def setup_method(self):
        self.metrics = HandPoseMetrics({"pck_thresholds": [0.02, 0.05]})
        np.random.seed(42)

    def test_mpjpe_identical(self):
        joints = np.random.rand(21, 3).astype(np.float32)
        err = self.metrics.compute_mpjpe(joints, joints)
        assert err == pytest.approx(0.0, abs=1e-6)

    def test_mpjpe_known(self):
        pred = np.zeros((21, 3))
        gt = np.ones((21, 3)) * 0.01
        err = self.metrics.compute_mpjpe(pred, gt)
        expected_mm = np.linalg.norm([0.01, 0.01, 0.01]) * 1000.0
        assert err == pytest.approx(expected_mm, abs=0.1)

    def test_pa_mpjpe_identical(self):
        joints = np.random.rand(21, 3).astype(np.float32)
        err = self.metrics.compute_pa_mpjpe(joints, joints)
        assert err == pytest.approx(0.0, abs=0.1)

    def test_pck_perfect(self):
        joints = np.random.rand(21, 3).astype(np.float32)
        pck = self.metrics.compute_pck(joints, joints, threshold=0.01)
        assert pck == 1.0

    def test_pck_none(self):
        pred = np.zeros((21, 3))
        gt = np.ones((21, 3)) * 10.0
        pck = self.metrics.compute_pck(pred, gt, threshold=0.01)
        assert pck == 0.0

    def test_auc(self):
        joints = np.random.rand(21, 3).astype(np.float32)
        auc = self.metrics.compute_auc(joints, joints)
        assert auc == pytest.approx(1.0, abs=0.05)

    def test_evaluate_single(self):
        pred = np.random.rand(21, 3).astype(np.float32)
        gt = pred + np.random.randn(21, 3).astype(np.float32) * 0.005
        result = self.metrics.evaluate_single(pred, gt)
        assert result.mpjpe > 0
        assert result.per_joint_error.shape == (21,)
        assert len(result.pck) == 2

    def test_evaluate_batch(self):
        results = []
        for _ in range(10):
            pred = np.random.rand(21, 3).astype(np.float32)
            gt = pred + np.random.randn(21, 3).astype(np.float32) * 0.005
            results.append(self.metrics.evaluate_single(pred, gt))
        summary = self.metrics.evaluate_batch(results)
        assert "mpjpe_mean" in summary
        assert "pa_mpjpe_mean" in summary
        assert summary["num_samples"] == 10
