"""MegaPose-based 6D pose estimator.

MegaPose extends CosyPose for novel objects by using a large-scale
render-and-compare approach with a learned scoring function. This module
implements the coarse+refine pipeline with multi-hypothesis scoring.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

from src.detection.detector import Detection

from .pose_estimator import PoseEstimator, PoseResult

logger = logging.getLogger(__name__)


class MegaPoseCoarseNet(nn.Module):
    """Coarse pose classifier over discretized viewpoint bins."""

    def __init__(self, n_views: int = 4608, render_size: int = 224):
        super().__init__()
        self.n_views = n_views
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 64, 7, stride=2, padding=3),  # RGB obs + RGB render
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, n_views)

    def forward(self, obs: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, rendered], dim=1)
        features = self.encoder(x).flatten(1)
        return self.classifier(features)


class MegaPoseRefineNet(nn.Module):
    """Refinement network predicting pose update."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 7),  # quaternion (4) + translation (3)
        )

    def forward(self, obs: torch.Tensor, rendered: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, rendered], dim=1)
        features = self.encoder(x).flatten(1)
        return self.head(features)


class MegaPoseEstimator(PoseEstimator):
    """MegaPose multi-hypothesis 6D pose estimator.

    Pipeline:
        1. Generate viewpoint grid covering SO(3)
        2. Score each viewpoint against observation
        3. Refine top-K hypotheses iteratively
        4. Select final pose by best refined score
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.device = "cuda:0"
        self.render_size = self.config.get("render_size", 224)
        self.n_iterations = self.config.get("n_iterations", 5)
        self.top_k = 5
        self.coarse_net: MegaPoseCoarseNet | None = None
        self.refine_net: MegaPoseRefineNet | None = None
        self.viewpoint_grid: np.ndarray | None = None

    def load_model(self, model_path: str = "", device: str = "cuda:0") -> None:
        self.device = device
        self.coarse_net = MegaPoseCoarseNet().to(device)
        self.refine_net = MegaPoseRefineNet().to(device)

        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            self.coarse_net.load_state_dict(checkpoint["coarse"])
            self.refine_net.load_state_dict(checkpoint["refine"])
            logger.info("MegaPose loaded from %s", model_path)
        else:
            logger.info("MegaPose initialized with random weights")

        self.coarse_net.eval()
        self.refine_net.eval()
        self.viewpoint_grid = self._generate_viewpoint_grid(576)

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
            mask = det.mask
            if mask is None:
                mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
                x1, y1, x2, y2 = det.bbox.astype(int)
                mask[max(0, y1):min(mask.shape[0], y2), max(0, x1):min(mask.shape[1], x2)] = 1

            R_init, t_init = self.estimate_from_depth(depth, mask, camera_k)

            hypotheses = self._score_viewpoints(rgb, depth, det, camera_k, mesh_db, R_init, t_init)
            hypotheses.sort(key=lambda x: x[2], reverse=True)
            top_hypotheses = hypotheses[:self.top_k]

            best_R, best_t, best_score = R_init, t_init, -1.0
            for R_hyp, t_hyp, _ in top_hypotheses:
                R_ref, t_ref = R_hyp.copy(), t_hyp.copy()
                for _ in range(self.n_iterations):
                    R_ref, t_ref = self._refine_step(rgb, depth, det, camera_k, mesh_db, R_ref, t_ref)

                score = self._compute_score(rgb, depth, det, camera_k, mesh_db, R_ref, t_ref)
                if score > best_score:
                    best_R, best_t, best_score = R_ref, t_ref, score

            results.append(PoseResult(
                rotation=best_R,
                translation=best_t,
                detection=det,
                score=best_score,
                object_id=det.class_name,
            ))

        return results

    def _score_viewpoints(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        det: Detection,
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        R_init: np.ndarray,
        t_init: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        scored: list[tuple[np.ndarray, np.ndarray, float]] = []
        if self.viewpoint_grid is None:
            return [(R_init, t_init, 0.0)]

        for vp_rot in self.viewpoint_grid[:64]:
            R_vp = Rotation.from_euler("ZYX", vp_rot, degrees=True).as_matrix()
            score = self._compute_score(rgb, depth, det, camera_k, mesh_db, R_vp, t_init)
            scored.append((R_vp, t_init, score))

        return scored

    def _refine_step(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        det: Detection,
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        R: np.ndarray,
        t: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs_crop = self._crop(rgb, det.bbox)
        rendered = self._render(R, t, camera_k, det.bbox, mesh_db, det.class_id)

        obs_t = torch.from_numpy(obs_crop).permute(2, 0, 1).unsqueeze(0).to(self.device)
        ren_t = torch.from_numpy(rendered).permute(2, 0, 1).unsqueeze(0).to(self.device)

        delta = self.refine_net(obs_t, ren_t)[0].cpu().numpy()

        dq = delta[:4]
        dq = dq / (np.linalg.norm(dq) + 1e-8)
        dt = delta[4:7]

        R_delta = Rotation.from_quat([dq[1], dq[2], dq[3], dq[0]]).as_matrix()
        return R_delta @ R, t + dt

    def _compute_score(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        det: Detection,
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        R: np.ndarray,
        t: np.ndarray,
    ) -> float:
        obs_crop = self._crop(rgb, det.bbox)
        rendered = self._render(R, t, camera_k, det.bbox, mesh_db, det.class_id)
        diff = np.abs(obs_crop - rendered).mean()
        return 1.0 / (1.0 + diff)

    def _crop(self, rgb: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb.shape[1], x2), min(rgb.shape[0], y2)
        crop = rgb[y1:y2, x1:x2]
        crop = cv2.resize(crop, (self.render_size, self.render_size))
        return crop.astype(np.float32) / 255.0

    def _render(
        self,
        R: np.ndarray,
        t: np.ndarray,
        camera_k: np.ndarray,
        bbox: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        class_id: int,
    ) -> np.ndarray:
        rendered = np.zeros((self.render_size, self.render_size, 3), dtype=np.float32)
        if mesh_db and class_id in mesh_db:
            points = mesh_db[class_id]
            transformed = (R @ points.T).T + t
            projected = camera_k @ transformed.T
            projected = projected[:2] / (projected[2:3] + 1e-8)

            x1, y1, x2, y2 = bbox.astype(int)
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            px = ((projected[0] - x1) / w * self.render_size).astype(int)
            py = ((projected[1] - y1) / h * self.render_size).astype(int)
            valid = (px >= 0) & (px < self.render_size) & (py >= 0) & (py < self.render_size)
            rendered[py[valid], px[valid]] = 0.5

        return rendered

    @staticmethod
    def _generate_viewpoint_grid(n: int) -> np.ndarray:
        """Generate approximately uniform SO(3) viewpoint grid using Fibonacci sphere."""
        golden = (1 + np.sqrt(5)) / 2
        indices = np.arange(n)

        theta = 2 * np.pi * indices / golden
        phi = np.arccos(1 - 2 * (indices + 0.5) / n)

        euler_z = np.degrees(theta)
        euler_y = np.degrees(phi)
        euler_x = np.linspace(0, 360, n, endpoint=False)

        return np.stack([euler_z, euler_y, euler_x], axis=-1)
