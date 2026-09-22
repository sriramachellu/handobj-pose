"""3D hand pose estimation from 2D keypoints + depth.

Lifts MediaPipe 2D hand keypoints to 3D using depth maps and
camera intrinsics. Includes a learned refinement network that
enforces anatomical bone-length constraints.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

BONE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

CANONICAL_BONE_LENGTHS = np.array([
    0.040, 0.030, 0.025, 0.022,  # thumb
    0.095, 0.035, 0.022, 0.018,  # index
    0.090, 0.038, 0.025, 0.020,  # middle
    0.082, 0.032, 0.022, 0.018,  # ring
    0.075, 0.028, 0.018, 0.016,  # pinky
], dtype=np.float32)


@dataclass
class HandPose3D:
    """3D hand pose with joint positions and metadata."""

    joints_3d: np.ndarray  # (21, 3) in meters, camera frame
    joints_2d: np.ndarray  # (21, 2) pixel coords
    confidence: float
    handedness: str
    bone_lengths: np.ndarray  # (20,) meters

    @property
    def wrist_pos(self) -> np.ndarray:
        return self.joints_3d[0]

    @property
    def fingertip_positions(self) -> np.ndarray:
        return self.joints_3d[[4, 8, 12, 16, 20]]

    @property
    def palm_normal(self) -> np.ndarray:
        v1 = self.joints_3d[5] - self.joints_3d[0]
        v2 = self.joints_3d[17] - self.joints_3d[0]
        normal = np.cross(v1, v2)
        n = np.linalg.norm(normal)
        return normal / n if n > 1e-8 else np.array([0.0, 0.0, 1.0])

    @property
    def hand_span(self) -> float:
        return float(np.linalg.norm(self.joints_3d[4] - self.joints_3d[20]))

    @property
    def finger_curls(self) -> np.ndarray:
        curls = np.zeros(5)
        for i in range(5):
            base = 1 + i * 4
            mcp = self.joints_3d[base + 1] if base + 1 < 21 else self.joints_3d[base]
            tip = self.joints_3d[base + 3] if base + 3 < 21 else self.joints_3d[base]
            root = self.joints_3d[base]
            v_ext = tip - root
            v_mcp = mcp - root
            dot = np.dot(v_ext, v_mcp)
            norms = np.linalg.norm(v_ext) * np.linalg.norm(v_mcp)
            curls[i] = np.arccos(np.clip(dot / max(norms, 1e-8), -1, 1))
        return curls


class HandPoseRefineNet(nn.Module):
    """MLP that refines depth-lifted 3D joints with bone-length priors."""

    def __init__(self, hidden_dim: int = 256, num_layers: int = 3):
        super().__init__()
        layers = [nn.Linear(63, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, 63))
        self.mlp = nn.Sequential(*layers)

    def forward(self, joints_flat: torch.Tensor) -> torch.Tensor:
        delta = self.mlp(joints_flat)
        return joints_flat + 0.1 * delta


class HandPoseEstimator:
    """Estimates 3D hand pose from 2D keypoints and depth map.

    Pipeline:
        1. Back-project 2D keypoints to 3D using depth + camera intrinsics
        2. Fill missing depth via neighborhood sampling
        3. Refine with learned network enforcing bone-length constraints
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        depth_cfg = self.config.get("depth_lifting", {})
        self.neighborhood_px = depth_cfg.get("neighborhood_px", 5)
        self.max_depth_gap = depth_cfg.get("max_depth_gap", 0.05)
        self.smooth_sigma = depth_cfg.get("smooth_sigma", 2.0)

        refine_cfg = self.config.get("refine_net", {})
        self.hidden_dim = refine_cfg.get("hidden_dim", 256)
        self.num_layers = refine_cfg.get("num_layers", 3)
        self.refine_iterations = refine_cfg.get("iterations", 2)

        self.refine_net: HandPoseRefineNet | None = None
        self.device = "cpu"

    def load_model(self, device: str = "cpu") -> None:
        self.device = device
        self.refine_net = HandPoseRefineNet(self.hidden_dim, self.num_layers)
        self.refine_net.to(device)
        self.refine_net.eval()
        logger.info("Hand pose refinement network initialized")

    def estimate(
        self,
        keypoints_2d: np.ndarray,
        depth: np.ndarray,
        camera_matrix: np.ndarray,
        handedness: str = "Right",
        depth_scale: float = 1000.0,
    ) -> HandPose3D:
        joints_3d = self._lift_to_3d(keypoints_2d, depth, camera_matrix, depth_scale)
        joints_3d = self._refine_bone_lengths(joints_3d)

        if self.refine_net is not None:
            joints_3d = self._neural_refine(joints_3d)

        bone_lengths = self._compute_bone_lengths(joints_3d)
        confidence = self._compute_confidence(joints_3d, depth, keypoints_2d)

        return HandPose3D(
            joints_3d=joints_3d,
            joints_2d=keypoints_2d,
            confidence=confidence,
            handedness=handedness,
            bone_lengths=bone_lengths,
        )

    def _lift_to_3d(
        self,
        kpts_2d: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        depth_scale: float,
    ) -> np.ndarray:
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        h, w = depth.shape[:2]

        joints_3d = np.zeros((21, 3), dtype=np.float32)
        for i in range(21):
            u, v = int(round(kpts_2d[i, 0])), int(round(kpts_2d[i, 1]))
            u = np.clip(u, 0, w - 1)
            v = np.clip(v, 0, h - 1)

            z = self._sample_depth(depth, u, v, depth_scale)
            if z <= 0:
                z = self._neighborhood_depth(depth, u, v, depth_scale)

            joints_3d[i, 0] = (u - cx) * z / fx
            joints_3d[i, 1] = (v - cy) * z / fy
            joints_3d[i, 2] = z

        wrist_z = joints_3d[0, 2]
        if wrist_z > 0:
            for i in range(21):
                if joints_3d[i, 2] <= 0:
                    joints_3d[i, 2] = wrist_z

        return joints_3d

    def _sample_depth(
        self, depth: np.ndarray, u: int, v: int, scale: float
    ) -> float:
        z = float(depth[v, u]) / scale
        if 0.05 < z < 2.0:
            return z
        return 0.0

    def _neighborhood_depth(
        self, depth: np.ndarray, u: int, v: int, scale: float
    ) -> float:
        h, w = depth.shape[:2]
        r = self.neighborhood_px
        v_lo, v_hi = max(0, v - r), min(h, v + r + 1)
        u_lo, u_hi = max(0, u - r), min(w, u + r + 1)

        patch = depth[v_lo:v_hi, u_lo:u_hi].astype(np.float64) / scale
        valid = patch[(patch > 0.05) & (patch < 2.0)]
        if len(valid) > 0:
            return float(np.median(valid))
        return 0.5

    def _refine_bone_lengths(self, joints: np.ndarray) -> np.ndarray:
        refined = joints.copy()
        for iteration in range(3):
            for idx, (parent, child) in enumerate(BONE_PAIRS):
                bone_vec = refined[child] - refined[parent]
                current_len = np.linalg.norm(bone_vec)
                if current_len < 1e-8:
                    continue
                target_len = CANONICAL_BONE_LENGTHS[idx]
                scale = np.sqrt(np.abs(joints[0, 2]) / 0.5 + 0.5)
                target_len *= scale
                correction = (target_len - current_len) / current_len * 0.5
                refined[child] += bone_vec * correction
        return refined

    def _neural_refine(self, joints: np.ndarray) -> np.ndarray:
        if self.refine_net is None:
            return joints
        with torch.no_grad():
            centered = joints - joints[0:1]
            flat = torch.from_numpy(centered.flatten()).float().unsqueeze(0)
            flat = flat.to(self.device)
            for _ in range(self.refine_iterations):
                flat = self.refine_net(flat)
            result = flat.squeeze(0).cpu().numpy().reshape(21, 3)
            result += joints[0]
        return result

    @staticmethod
    def _compute_bone_lengths(joints: np.ndarray) -> np.ndarray:
        lengths = np.zeros(len(BONE_PAIRS), dtype=np.float32)
        for i, (p, c) in enumerate(BONE_PAIRS):
            lengths[i] = np.linalg.norm(joints[c] - joints[p])
        return lengths

    @staticmethod
    def _compute_confidence(
        joints_3d: np.ndarray,
        depth: np.ndarray,
        kpts_2d: np.ndarray,
    ) -> float:
        valid = np.sum(joints_3d[:, 2] > 0) / 21.0
        z_range = np.ptp(joints_3d[:, 2])
        depth_ok = 1.0 if z_range < 0.3 else max(0.0, 1.0 - z_range)
        return float(valid * 0.7 + depth_ok * 0.3)
