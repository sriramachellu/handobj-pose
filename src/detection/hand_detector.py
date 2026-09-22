"""MediaPipe-based hand detector with 21 keypoint detection.

Detects hands in RGB images, returns 2D keypoints (21 joints),
bounding boxes, handedness (left/right), and confidence scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

logger = logging.getLogger(__name__)

HAND_JOINTS = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
]

FINGERTIP_IDS = [4, 8, 12, 16, 20]


@dataclass
class HandDetection:
    """Detected hand with 2D keypoints and metadata."""

    keypoints_2d: np.ndarray  # (21, 2) pixel coords
    confidence: float
    handedness: str  # "Left" or "Right"
    handedness_score: float
    bbox: np.ndarray  # [x1, y1, x2, y2]

    @property
    def wrist(self) -> np.ndarray:
        return self.keypoints_2d[0]

    @property
    def fingertips(self) -> np.ndarray:
        return self.keypoints_2d[FINGERTIP_IDS]

    @property
    def center(self) -> np.ndarray:
        return np.mean(self.keypoints_2d, axis=0)

    @property
    def palm_center(self) -> np.ndarray:
        palm_ids = [0, 5, 9, 13, 17]
        return np.mean(self.keypoints_2d[palm_ids], axis=0)


class HandDetector:
    """MediaPipe Hands detector wrapper.

    Detects up to 2 hands per frame, returning 21 keypoints per hand
    with handedness classification (left/right).
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.max_hands = self.config.get("max_num_hands", 2)
        self.min_detection_conf = self.config.get("min_detection_confidence", 0.7)
        self.min_tracking_conf = self.config.get("min_tracking_confidence", 0.5)
        self.model_complexity = self.config.get("model_complexity", 1)
        self._hands = None

    def load_model(self) -> None:
        try:
            import mediapipe as mp
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.min_detection_conf,
                min_tracking_confidence=self.min_tracking_conf,
                model_complexity=self.model_complexity,
            )
            logger.info("MediaPipe Hands model loaded")
        except ImportError:
            logger.warning("MediaPipe not available, using synthetic hand detector")
            self._hands = None

    def detect(self, rgb: np.ndarray) -> list[HandDetection]:
        if self._hands is None:
            return self._detect_synthetic(rgb)

        h, w = rgb.shape[:2]
        results = self._hands.process(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))

        detections = []
        if results.multi_hand_landmarks:
            for hand_lm, hand_info in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                kpts = np.array(
                    [[lm.x * w, lm.y * h] for lm in hand_lm.landmark],
                    dtype=np.float32,
                )

                x_min, y_min = kpts.min(axis=0)
                x_max, y_max = kpts.max(axis=0)
                pad = max(x_max - x_min, y_max - y_min) * 0.1
                bbox = np.array([
                    max(0, x_min - pad), max(0, y_min - pad),
                    min(w, x_max + pad), min(h, y_max + pad),
                ], dtype=np.float32)

                handedness = hand_info.classification[0].label
                hand_score = hand_info.classification[0].score
                confidence = np.mean([lm.visibility for lm in hand_lm.landmark])

                detections.append(HandDetection(
                    keypoints_2d=kpts,
                    confidence=float(confidence),
                    handedness=handedness,
                    handedness_score=float(hand_score),
                    bbox=bbox,
                ))

        return detections

    def _detect_synthetic(self, rgb: np.ndarray) -> list[HandDetection]:
        """Generate a plausible synthetic hand detection for demo/testing."""
        h, w = rgb.shape[:2]
        cx, cy = w * 0.4, h * 0.5
        scale = min(w, h) * 0.15

        kpts = np.zeros((21, 2), dtype=np.float32)
        kpts[0] = [cx, cy + scale * 1.2]  # wrist

        finger_angles = [-0.3, -0.15, 0.0, 0.15, 0.3]
        finger_lengths = [0.7, 1.0, 1.1, 1.0, 0.8]

        for f_idx in range(5):
            base_idx = 1 + f_idx * 4
            angle = finger_angles[f_idx]
            length = finger_lengths[f_idx]
            dx = np.sin(angle)
            dy = -np.cos(angle)
            for j in range(4):
                t = (j + 1) / 4.0 * length
                kpts[base_idx + j] = [
                    cx + dx * t * scale + np.random.randn() * 2,
                    cy + dy * t * scale + np.random.randn() * 2,
                ]

        x_min, y_min = kpts.min(axis=0)
        x_max, y_max = kpts.max(axis=0)
        pad = max(x_max - x_min, y_max - y_min) * 0.1
        bbox = np.array([x_min - pad, y_min - pad, x_max + pad, y_max + pad])

        return [HandDetection(
            keypoints_2d=kpts,
            confidence=0.95,
            handedness="Right",
            handedness_score=0.98,
            bbox=bbox,
        )]

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
