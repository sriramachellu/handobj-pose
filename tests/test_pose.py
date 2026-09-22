"""Tests for pose estimation data structures and utilities."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.detection.detector import Detection
from src.pose.pose_estimator import PoseResult


class TestPoseResult:
    def setup_method(self):
        self.det = Detection(
            class_id=0, class_name="box", confidence=0.9,
            bbox=np.array([0, 0, 100, 100], dtype=np.float32),
        )

    def test_identity_pose(self):
        pose = PoseResult(
            rotation=np.eye(3),
            translation=np.zeros(3),
            detection=self.det,
        )
        T = pose.transform_4x4
        np.testing.assert_array_almost_equal(T, np.eye(4))

    def test_transform_4x4(self):
        R = Rotation.from_euler("Z", 90, degrees=True).as_matrix()
        t = np.array([1.0, 2.0, 3.0])
        pose = PoseResult(rotation=R, translation=t, detection=self.det)

        T = pose.transform_4x4
        assert T.shape == (4, 4)
        np.testing.assert_array_almost_equal(T[:3, :3], R)
        np.testing.assert_array_almost_equal(T[:3, 3], t)
        np.testing.assert_array_almost_equal(T[3], [0, 0, 0, 1])

    def test_euler_angles(self):
        R = Rotation.from_euler("ZYX", [45, 30, 15], degrees=True).as_matrix()
        pose = PoseResult(rotation=R, translation=np.zeros(3), detection=self.det)
        euler = pose.euler_angles
        np.testing.assert_array_almost_equal(euler, [45, 30, 15], decimal=5)

    def test_quaternion(self):
        R = np.eye(3)
        pose = PoseResult(rotation=R, translation=np.zeros(3), detection=self.det)
        q = pose.quaternion
        np.testing.assert_array_almost_equal(q, [1, 0, 0, 0], decimal=5)

    def test_quaternion_normalization(self):
        R = Rotation.from_euler("Z", 90, degrees=True).as_matrix()
        pose = PoseResult(rotation=R, translation=np.zeros(3), detection=self.det)
        q = pose.quaternion
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-6)
