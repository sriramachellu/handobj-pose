"""Tests for Kalman filter pose tracking."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.detection.detector import Detection
from src.pose.pose_estimator import PoseResult
from src.tracking.kalman_tracker import KalmanPoseTracker


def _make_pose(x: float, y: float, z: float, class_name: str = "box") -> PoseResult:
    det = Detection(
        class_id=0, class_name=class_name, confidence=0.9,
        bbox=np.array([0, 0, 100, 100], dtype=np.float32),
    )
    return PoseResult(
        rotation=np.eye(3),
        translation=np.array([x, y, z]),
        detection=det,
        score=0.9,
        object_id=class_name,
    )


class TestKalmanTracker:
    def test_new_track_creation(self):
        tracker = KalmanPoseTracker({"min_hits": 1})
        pose = _make_pose(0.5, 0.3, 1.0)
        tracks = tracker.update([pose])
        assert len(tracks) == 1
        assert tracks[0].class_name == "box"

    def test_track_continuity(self):
        tracker = KalmanPoseTracker({"min_hits": 2})

        tracker.update([_make_pose(0.5, 0.3, 1.0)])
        tracks = tracker.update([_make_pose(0.51, 0.31, 1.01)])

        assert len(tracks) == 1
        assert tracks[0].hits == 2

    def test_multiple_objects(self):
        tracker = KalmanPoseTracker({"min_hits": 1})
        poses = [
            _make_pose(0.0, 0.0, 1.0, "can"),
            _make_pose(0.5, 0.5, 1.0, "box"),
        ]
        tracks = tracker.update(poses)
        assert len(tracks) == 2

    def test_track_death(self):
        tracker = KalmanPoseTracker({"min_hits": 1, "max_age": 2})

        tracker.update([_make_pose(0.5, 0.3, 1.0)])
        tracker.update([])  # no detections
        tracker.update([])  # no detections
        tracks = tracker.update([])
        assert len(tracks) == 0

    def test_reset(self):
        tracker = KalmanPoseTracker({"min_hits": 1})
        tracker.update([_make_pose(0.5, 0.3, 1.0)])
        tracker.reset()
        assert len(tracker.tracks) == 0

    def test_tracked_object_properties(self):
        tracker = KalmanPoseTracker({"min_hits": 1})
        tracks = tracker.update([_make_pose(0.5, 0.3, 1.0)])
        track = tracks[0]

        np.testing.assert_array_almost_equal(track.position, [0.5, 0.3, 1.0], decimal=1)
        assert track.transform_4x4.shape == (4, 4)
        assert track.is_confirmed
