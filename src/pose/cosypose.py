"""CosyPose-based 6D pose estimator.

CosyPose uses a coarse-to-fine approach: a coarse model predicts initial
poses, then a refiner network iteratively improves them. This module
implements the core render-and-compare loop with learned pose regression.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.detection.detector import Detection

from .pose_estimator import PoseEstimator, PoseResult

logger = logging.getLogger(__name__)


class CoarsePoseNet(nn.Module):
    """Coarse pose prediction from cropped RGB observation."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.pose_head = nn.Linear(256, 9)  # 6D rotation (6) + translation (3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x).flatten(1)
        return self.pose_head(features)


class RefineNet(nn.Module):
    """Iterative pose refinement network."""

    def __init__(self):
        super().__init__()
        self.obs_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.render_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 9),
        )

    def forward(self, obs: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
        obs_feat = self.obs_encoder(obs).flatten(1)
        render_feat = self.render_encoder(rendered).flatten(1)
        combined = torch.cat([obs_feat, render_feat], dim=-1)
        return self.delta_head(combined)


class CosyPoseEstimator(PoseEstimator):
    """CosyPose coarse-to-fine 6D pose estimator.

    Pipeline:
        1. Crop detected object region
        2. Predict coarse pose using CoarsePoseNet
        3. Iteratively refine using RefineNet with render-and-compare
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.device = "cuda:0"
        self.n_coarse = self.config.get("n_coarse", 1)
        self.n_refine = self.config.get("n_refine", 4)
        self.coarse_net: CoarsePoseNet | None = None
        self.refine_net: RefineNet | None = None
        self.crop_size = 224

    def load_model(self, model_path: str = "", device: str = "cuda:0") -> None:
        self.device = device
        self.coarse_net = CoarsePoseNet().to(device)
        self.refine_net = RefineNet().to(device)

        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            self.coarse_net.load_state_dict(checkpoint["coarse"])
            self.refine_net.load_state_dict(checkpoint["refine"])
            logger.info("CosyPose loaded from %s", model_path)
        else:
            logger.info("CosyPose initialized with random weights")

        self.coarse_net.eval()
        self.refine_net.eval()

    @torch.no_grad()
    def estimate(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        detections: list[Detection],
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None = None,
    ) -> list[PoseResult]:
        results: list[PoseResult] = []

        for det in detections:
            crop = self._crop_and_resize(rgb, det.bbox)
            crop_tensor = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).to(self.device)

            coarse_out = self.coarse_net(crop_tensor)[0].cpu().numpy()
            R = self._rotation_6d_to_matrix(coarse_out[:6])
            t = coarse_out[6:9]

            if det.mask is not None:
                R_depth, t_depth = self.estimate_from_depth(depth, det.mask, camera_k)
                t = t_depth

            for _ in range(self.n_refine):
                rendered = self._render_at_pose(R, t, camera_k, det.bbox, mesh_db, det.class_id)
                rendered_tensor = torch.from_numpy(rendered).permute(2, 0, 1).unsqueeze(0).to(self.device)
                delta = self.refine_net(crop_tensor, rendered_tensor)[0].cpu().numpy()
                R_delta = self._rotation_6d_to_matrix(delta[:6])
                R = R_delta @ R
                t = t + delta[6:9]

            results.append(PoseResult(
                rotation=R,
                translation=t,
                detection=det,
                score=float(det.confidence),
                object_id=det.class_name,
            ))

        return results

    def _crop_and_resize(self, rgb: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb.shape[1], x2), min(rgb.shape[0], y2)
        crop = rgb[y1:y2, x1:x2]
        crop = cv2.resize(crop, (self.crop_size, self.crop_size))
        return crop.astype(np.float32) / 255.0

    def _render_at_pose(
        self,
        R: np.ndarray,
        t: np.ndarray,
        camera_k: np.ndarray,
        bbox: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        class_id: int,
    ) -> np.ndarray:
        rendered = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.float32)
        if mesh_db and class_id in mesh_db:
            points = mesh_db[class_id]
            transformed = (R @ points.T).T + t
            projected = camera_k @ transformed.T
            projected = projected[:2] / (projected[2:3] + 1e-8)

            x1, y1, x2, y2 = bbox.astype(int)
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            px = ((projected[0] - x1) / w * self.crop_size).astype(int)
            py = ((projected[1] - y1) / h * self.crop_size).astype(int)
            valid = (px >= 0) & (px < self.crop_size) & (py >= 0) & (py < self.crop_size)
            z_norm = transformed[valid, 2]
            if len(z_norm) > 0:
                z_norm = (z_norm - z_norm.min()) / (z_norm.max() - z_norm.min() + 1e-8)
                rendered[py[valid], px[valid]] = np.stack([z_norm] * 3, axis=-1)

        return rendered

    @staticmethod
    def _rotation_6d_to_matrix(r6d: np.ndarray) -> np.ndarray:
        """Convert 6D rotation representation to 3x3 matrix (Zhou et al.)."""
        a1 = r6d[:3]
        a2 = r6d[3:6]

        b1 = a1 / (np.linalg.norm(a1) + 1e-8)
        b2 = a2 - np.dot(b1, a2) * b1
        b2 = b2 / (np.linalg.norm(b2) + 1e-8)
        b3 = np.cross(b1, b2)

        return np.stack([b1, b2, b3], axis=-1)
