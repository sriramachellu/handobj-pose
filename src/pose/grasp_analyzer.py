"""Grasp analysis for hand-object interaction.

Classifies grasp type (power, precision, pinch, lateral, tripod),
detects contact points between hand and object surface, and computes
grasp quality metrics for robotic manipulation planning.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class GraspType(Enum):
    POWER = "power"
    PRECISION = "precision"
    PINCH = "pinch"
    LATERAL = "lateral"
    TRIPOD = "tripod"
    NO_GRASP = "no_grasp"


GRASP_DESCRIPTIONS = {
    GraspType.POWER: "Full hand wrap around object",
    GraspType.PRECISION: "Fingertip-only fine manipulation",
    GraspType.PINCH: "Thumb-index two-finger pinch",
    GraspType.LATERAL: "Thumb pressing against index side",
    GraspType.TRIPOD: "Thumb + index + middle tripod grip",
    GraspType.NO_GRASP: "Hand not grasping object",
}


@dataclass
class ContactPoint:
    """A contact point between hand and object surface."""

    hand_joint_id: int
    hand_joint_name: str
    position_3d: np.ndarray  # (3,) contact position in camera frame
    distance: float  # meters, hand-to-surface distance
    normal: np.ndarray  # (3,) surface normal at contact

    @property
    def is_contact(self) -> bool:
        return self.distance < 0.015


@dataclass
class GraspResult:
    """Complete grasp analysis result."""

    grasp_type: GraspType
    grasp_confidence: float
    contact_points: list[ContactPoint]
    grasp_quality: float  # 0-1 stability score
    aperture: float  # hand opening in meters
    force_closure: bool

    @property
    def n_contacts(self) -> int:
        return sum(1 for c in self.contact_points if c.is_contact)

    @property
    def description(self) -> str:
        return GRASP_DESCRIPTIONS.get(self.grasp_type, "Unknown grasp")


class GraspClassifierNet(nn.Module):
    """MLP classifier for grasp type from hand-object features."""

    def __init__(self, input_dim: int = 78, hidden_dim: int = 128, n_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraspAnalyzer:
    """Analyzes hand-object interaction for grasp classification.

    Pipeline:
        1. Compute hand-object distances for each joint
        2. Identify contact points (distance < threshold)
        3. Extract geometric features (curl, spread, approach angle)
        4. Classify grasp type via rule-based or learned classifier
        5. Compute grasp quality metrics
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.contact_threshold = self.config.get("contact_threshold", 0.015)
        self.classifier: GraspClassifierNet | None = None
        self.device = "cpu"

    def load_model(self, device: str = "cpu") -> None:
        self.device = device
        self.classifier = GraspClassifierNet()
        self.classifier.to(device)
        self.classifier.eval()
        logger.info("Grasp classifier initialized")

    def analyze(
        self,
        hand_joints_3d: np.ndarray,
        object_points: np.ndarray,
        object_center: np.ndarray,
        object_normals: np.ndarray | None = None,
    ) -> GraspResult:
        contacts = self._find_contacts(
            hand_joints_3d, object_points, object_normals
        )
        features = self._extract_features(hand_joints_3d, object_center, contacts)
        grasp_type, confidence = self._classify_grasp(features, contacts)
        quality = self._compute_quality(contacts, hand_joints_3d, object_center)
        aperture = self._compute_aperture(hand_joints_3d)
        force_closure = self._check_force_closure(contacts)

        return GraspResult(
            grasp_type=grasp_type,
            grasp_confidence=confidence,
            contact_points=contacts,
            grasp_quality=quality,
            aperture=aperture,
            force_closure=force_closure,
        )

    def _find_contacts(
        self,
        joints: np.ndarray,
        obj_pts: np.ndarray,
        obj_normals: np.ndarray | None,
    ) -> list[ContactPoint]:
        from src.detection.hand_detector import HAND_JOINTS

        contacts = []
        for j_idx in range(21):
            joint_pos = joints[j_idx]
            dists = np.linalg.norm(obj_pts - joint_pos, axis=1)
            min_idx = np.argmin(dists)
            min_dist = dists[min_idx]

            if obj_normals is not None and len(obj_normals) > min_idx:
                normal = obj_normals[min_idx]
            else:
                direction = joint_pos - obj_pts[min_idx]
                n = np.linalg.norm(direction)
                normal = direction / n if n > 1e-8 else np.array([0.0, 0.0, 1.0])

            contacts.append(ContactPoint(
                hand_joint_id=j_idx,
                hand_joint_name=HAND_JOINTS[j_idx],
                position_3d=obj_pts[min_idx].copy(),
                distance=float(min_dist),
                normal=normal,
            ))

        return contacts

    def _extract_features(
        self,
        joints: np.ndarray,
        obj_center: np.ndarray,
        contacts: list[ContactPoint],
    ) -> np.ndarray:
        features = []

        contact_dists = np.array([c.distance for c in contacts])
        features.extend(contact_dists)  # 21 values

        for i in range(5):
            tip = joints[4 + i * 4]
            base = joints[1 + i * 4]
            curl = np.linalg.norm(tip - base)
            features.append(curl)
        # 5 values

        wrist_to_obj = obj_center - joints[0]
        features.extend(wrist_to_obj)  # 3 values

        for i in range(5):
            tip = joints[4 + i * 4]
            tip_to_obj = obj_center - tip
            features.extend(tip_to_obj)  # 15 values

        thumb_tip = joints[4]
        for i in range(1, 5):
            other_tip = joints[4 + i * 4]
            spread = np.linalg.norm(thumb_tip - other_tip)
            features.append(spread)
        # 4 values

        wrist = joints[0]
        middle_mcp = joints[9]
        hand_dir = middle_mcp - wrist
        n = np.linalg.norm(hand_dir)
        if n > 1e-8:
            hand_dir /= n
        approach = np.dot(hand_dir, wrist_to_obj / max(np.linalg.norm(wrist_to_obj), 1e-8))
        features.append(approach)  # 1 value

        n_contacts = sum(1 for c in contacts if c.is_contact)
        features.append(n_contacts / 21.0)  # 1 value

        # pad to fixed size
        while len(features) < 78:
            features.append(0.0)

        return np.array(features[:78], dtype=np.float32)

    def _classify_grasp(
        self, features: np.ndarray, contacts: list[ContactPoint]
    ) -> tuple[GraspType, float]:
        n_contacts = sum(1 for c in contacts if c.is_contact)

        if n_contacts == 0:
            return GraspType.NO_GRASP, 0.95

        fingertip_ids = [4, 8, 12, 16, 20]
        tip_contacts = sum(
            1 for idx in fingertip_ids if contacts[idx].is_contact
        )
        palm_contacts = sum(
            1 for idx in [0, 5, 9, 13, 17] if contacts[idx].is_contact
        )

        thumb_contact = contacts[4].is_contact
        index_contact = contacts[8].is_contact
        middle_contact = contacts[12].is_contact

        if palm_contacts >= 2 and n_contacts >= 8:
            return GraspType.POWER, 0.85

        if thumb_contact and index_contact and middle_contact and tip_contacts == 3:
            return GraspType.TRIPOD, 0.80

        if thumb_contact and index_contact and tip_contacts == 2:
            index_side = contacts[7].is_contact or contacts[6].is_contact
            if index_side:
                return GraspType.LATERAL, 0.75
            return GraspType.PINCH, 0.82

        if tip_contacts >= 2 and palm_contacts == 0:
            return GraspType.PRECISION, 0.78

        if n_contacts >= 5:
            return GraspType.POWER, 0.60

        return GraspType.PRECISION, 0.55

    def _compute_quality(
        self,
        contacts: list[ContactPoint],
        joints: np.ndarray,
        obj_center: np.ndarray,
    ) -> float:
        active = [c for c in contacts if c.is_contact]
        if len(active) < 2:
            return 0.0

        coverage = len(active) / 21.0

        positions = np.array([c.position_3d for c in active])
        centroid = positions.mean(axis=0)
        spread = np.mean(np.linalg.norm(positions - centroid, axis=1))
        spread_score = min(1.0, spread / 0.05)

        normals = np.array([c.normal for c in active])
        normal_diversity = 0.0
        for i in range(len(normals)):
            for j in range(i + 1, len(normals)):
                normal_diversity += 1.0 - abs(np.dot(normals[i], normals[j]))
        n_pairs = max(1, len(normals) * (len(normals) - 1) // 2)
        normal_diversity /= n_pairs

        return float(np.clip(
            coverage * 0.3 + spread_score * 0.3 + normal_diversity * 0.4,
            0.0, 1.0,
        ))

    @staticmethod
    def _compute_aperture(joints: np.ndarray) -> float:
        thumb_tip = joints[4]
        fingertips = joints[[8, 12, 16, 20]]
        dists = np.linalg.norm(fingertips - thumb_tip, axis=1)
        return float(np.max(dists))

    @staticmethod
    def _check_force_closure(contacts: list[ContactPoint]) -> bool:
        active = [c for c in contacts if c.is_contact]
        if len(active) < 3:
            return False
        normals = np.array([c.normal for c in active])
        has_opposing = False
        for i in range(len(normals)):
            for j in range(i + 1, len(normals)):
                if np.dot(normals[i], normals[j]) < -0.3:
                    has_opposing = True
                    break
        return has_opposing
