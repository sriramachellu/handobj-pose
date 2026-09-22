"""Tests for hand detection and 3D pose estimation modules."""

import numpy as np
import pytest

from src.detection.hand_detector import (
    HandDetection, HandDetector, HAND_JOINTS, HAND_BONES, FINGERTIP_IDS,
)
from src.pose.hand_pose import (
    HandPose3D, HandPoseEstimator, BONE_PAIRS, CANONICAL_BONE_LENGTHS,
)


class TestHandDetection:
    def test_hand_detection_dataclass(self):
        kpts = np.random.rand(21, 2).astype(np.float32) * 100 + 100
        det = HandDetection(
            keypoints_2d=kpts,
            confidence=0.95,
            handedness="Right",
            handedness_score=0.98,
            bbox=np.array([100, 100, 300, 300]),
        )
        assert det.keypoints_2d.shape == (21, 2)
        assert det.handedness == "Right"
        assert det.wrist.shape == (2,)
        assert det.fingertips.shape == (5, 2)
        assert det.center.shape == (2,)
        assert det.palm_center.shape == (2,)

    def test_synthetic_detector(self):
        detector = HandDetector({"max_num_hands": 2})
        detector.load_model()  # falls back to synthetic
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = detector.detect(rgb)
        assert len(dets) >= 1
        assert dets[0].keypoints_2d.shape == (21, 2)
        assert dets[0].handedness in ("Left", "Right")

    def test_hand_joints_list(self):
        assert len(HAND_JOINTS) == 21
        assert HAND_JOINTS[0] == "wrist"
        assert HAND_JOINTS[4] == "thumb_tip"
        assert HAND_JOINTS[8] == "index_tip"

    def test_hand_bones(self):
        assert len(HAND_BONES) == 23
        for parent, child in HAND_BONES:
            assert 0 <= parent < 21
            assert 0 <= child < 21

    def test_fingertip_ids(self):
        assert FINGERTIP_IDS == [4, 8, 12, 16, 20]


class TestHandPose3D:
    def _make_hand_pose(self) -> HandPose3D:
        joints = np.random.rand(21, 3).astype(np.float32) * 0.1
        joints[:, 2] += 0.5
        bones = np.random.rand(20).astype(np.float32) * 0.03
        return HandPose3D(
            joints_3d=joints,
            joints_2d=np.random.rand(21, 2).astype(np.float32) * 100,
            confidence=0.85,
            handedness="Right",
            bone_lengths=bones,
        )

    def test_properties(self):
        hp = self._make_hand_pose()
        assert hp.wrist_pos.shape == (3,)
        assert hp.fingertip_positions.shape == (5, 3)
        assert hp.palm_normal.shape == (3,)
        assert abs(np.linalg.norm(hp.palm_normal) - 1.0) < 1e-5
        assert hp.hand_span > 0
        assert hp.finger_curls.shape == (5,)

    def test_estimator_lift(self):
        est = HandPoseEstimator()
        est.load_model("cpu")

        kpts = np.random.rand(21, 2).astype(np.float32) * np.array([640, 480])
        depth = np.full((480, 640), 500, dtype=np.uint16)
        K = np.array([[617, 0, 320], [0, 617, 240], [0, 0, 1]], dtype=np.float64)

        hp = est.estimate(kpts, depth, K, "Right", depth_scale=1000.0)
        assert hp.joints_3d.shape == (21, 3)
        assert hp.bone_lengths.shape == (20,)
        assert 0 <= hp.confidence <= 1

    def test_bone_pairs(self):
        assert len(BONE_PAIRS) == 20
        for p, c in BONE_PAIRS:
            assert 0 <= p < 21
            assert 0 <= c < 21

    def test_canonical_bone_lengths(self):
        assert len(CANONICAL_BONE_LENGTHS) == 20
        assert all(l > 0 for l in CANONICAL_BONE_LENGTHS)
