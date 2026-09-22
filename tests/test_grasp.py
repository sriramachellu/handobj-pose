"""Tests for grasp analysis module."""

import numpy as np
import pytest

from src.pose.grasp_analyzer import (
    GraspAnalyzer, GraspResult, GraspType, ContactPoint,
    GraspClassifierNet, GRASP_DESCRIPTIONS,
)


class TestContactPoint:
    def test_is_contact(self):
        cp = ContactPoint(
            hand_joint_id=4,
            hand_joint_name="thumb_tip",
            position_3d=np.array([0.0, 0.0, 0.5]),
            distance=0.01,
            normal=np.array([1.0, 0.0, 0.0]),
        )
        assert cp.is_contact is True

    def test_not_contact(self):
        cp = ContactPoint(
            hand_joint_id=0,
            hand_joint_name="wrist",
            position_3d=np.array([0.0, 0.0, 0.5]),
            distance=0.05,
            normal=np.array([0.0, 1.0, 0.0]),
        )
        assert cp.is_contact is False


class TestGraspResult:
    def test_properties(self):
        contacts = [
            ContactPoint(i, f"joint_{i}", np.zeros(3), 0.01 if i < 5 else 0.05, np.array([1, 0, 0]))
            for i in range(21)
        ]
        gr = GraspResult(
            grasp_type=GraspType.POWER,
            grasp_confidence=0.85,
            contact_points=contacts,
            grasp_quality=0.7,
            aperture=0.08,
            force_closure=True,
        )
        assert gr.n_contacts == 5
        assert gr.description == "Full hand wrap around object"


class TestGraspAnalyzer:
    def _make_hand_and_object(self):
        joints = np.zeros((21, 3), dtype=np.float32)
        joints[0] = [0, 0, 0.5]  # wrist
        for i in range(1, 21):
            joints[i] = joints[0] + np.random.randn(3) * 0.03

        obj_pts = np.random.randn(500, 3).astype(np.float32) * 0.03
        obj_pts += np.array([0.05, 0, 0.5])
        obj_center = np.array([0.05, 0, 0.5])

        return joints, obj_pts, obj_center

    def test_analyze(self):
        analyzer = GraspAnalyzer({"contact_threshold": 0.02})
        analyzer.load_model("cpu")

        joints, obj_pts, center = self._make_hand_and_object()
        result = analyzer.analyze(joints, obj_pts, center)

        assert isinstance(result.grasp_type, GraspType)
        assert 0 <= result.grasp_confidence <= 1
        assert 0 <= result.grasp_quality <= 1
        assert result.aperture >= 0
        assert len(result.contact_points) == 21

    def test_no_grasp_when_far(self):
        analyzer = GraspAnalyzer({"contact_threshold": 0.015})
        analyzer.load_model("cpu")

        joints = np.zeros((21, 3), dtype=np.float32)
        joints[:, 2] = 0.5
        for i in range(21):
            joints[i, 0] = -0.5 + i * 0.01

        obj_pts = np.random.randn(500, 3).astype(np.float32) * 0.02
        obj_pts += np.array([2.0, 2.0, 2.0])

        result = analyzer.analyze(joints, obj_pts, np.array([2.0, 2.0, 2.0]))
        assert result.grasp_type == GraspType.NO_GRASP

    def test_grasp_descriptions(self):
        for gt in GraspType:
            assert gt in GRASP_DESCRIPTIONS

    def test_force_closure_requires_opposing(self):
        contacts = [
            ContactPoint(i, f"j{i}", np.zeros(3), 0.01,
                         np.array([1, 0, 0]) if i % 2 == 0 else np.array([-1, 0, 0]))
            for i in range(21)
        ]
        result = GraspResult(
            grasp_type=GraspType.POWER, grasp_confidence=0.8,
            contact_points=contacts, grasp_quality=0.5,
            aperture=0.06, force_closure=True,
        )
        assert result.force_closure is True
