"""FoundationPose-based 6D pose estimator.

FoundationPose uses neural implicit representations (NeRF) combined with
render-and-compare for model-free 6D object pose estimation. This module
wraps the FoundationPose pipeline with depth-based initialization and
iterative refinement.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.detection.detector import Detection

from .pose_estimator import PoseEstimator, PoseResult

logger = logging.getLogger(__name__)


class FeatureExtractor(nn.Module):
    """ResNet-based feature extractor for render-and-compare scoring."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 64, 7, stride=2, padding=3),  # RGBD input
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            self._make_block(64, 128, stride=2),
            self._make_block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, feature_dim)

    def _make_block(self, in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.fc(features.flatten(1))


class PoseRefineNet(nn.Module):
    """Network for iterative pose refinement via delta prediction."""

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 7),  # 4 quaternion + 3 translation delta
        )

    def forward(self, obs_feat: torch.Tensor, render_feat: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([obs_feat, render_feat], dim=-1)
        return self.mlp(combined)


class FoundationPoseEstimator(PoseEstimator):
    """FoundationPose-style estimator with render-and-compare refinement.

    Pipeline:
        1. Generate initial pose hypotheses from depth + PCA
        2. Score hypotheses using learned feature comparison
        3. Iteratively refine best hypothesis via delta prediction
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.device = "cuda:0"
        self.refine_iterations = self.config.get("refine_iterations", 5)
        self.num_hypotheses = self.config.get("num_hypotheses", 64)
        self.score_threshold = self.config.get("score_threshold", 0.1)
        self.feature_extractor: FeatureExtractor | None = None
        self.refine_net: PoseRefineNet | None = None
        self.crop_size = 224

    def load_model(self, model_path: str = "", device: str = "cuda:0") -> None:
        self.device = device
        self.feature_extractor = FeatureExtractor().to(device)
        self.refine_net = PoseRefineNet().to(device)

        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            self.feature_extractor.load_state_dict(checkpoint["feature_extractor"])
            self.refine_net.load_state_dict(checkpoint["refine_net"])
            logger.info("FoundationPose loaded from %s", model_path)
        else:
            logger.info("FoundationPose initialized with random weights (no checkpoint)")

        self.feature_extractor.eval()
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
            mask = det.mask
            if mask is None:
                mask = self._bbox_to_mask(det.bbox, rgb.shape[:2])

            R_init, t_init = self.estimate_from_depth(depth, mask, camera_k)
            hypotheses = self._generate_hypotheses(R_init, t_init, self.num_hypotheses)

            crop_rgbd = self._crop_rgbd(rgb, depth, det.bbox)
            obs_feat = self._extract_features(crop_rgbd)

            best_R, best_t, best_score = R_init, t_init, -1.0
            for R_hyp, t_hyp in hypotheses:
                rendered = self._render_hypothesis(R_hyp, t_hyp, camera_k, det.bbox, mesh_db, det.class_id)
                render_feat = self._extract_features(rendered)
                score = float(F.cosine_similarity(obs_feat, render_feat).item())
                if score > best_score:
                    best_R, best_t, best_score = R_hyp, t_hyp, score

            for _ in range(self.refine_iterations):
                rendered = self._render_hypothesis(best_R, best_t, camera_k, det.bbox, mesh_db, det.class_id)
                render_feat = self._extract_features(rendered)
                delta = self.refine_net(obs_feat, render_feat)[0].cpu().numpy()
                best_R, best_t = self._apply_delta(best_R, best_t, delta)

            results.append(PoseResult(
                rotation=best_R,
                translation=best_t,
                detection=det,
                score=best_score,
                object_id=det.class_name,
            ))

        return results

    def _crop_rgbd(self, rgb: np.ndarray, depth: np.ndarray, bbox: np.ndarray) -> torch.Tensor:
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb.shape[1], x2), min(rgb.shape[0], y2)

        crop_rgb = cv2.resize(rgb[y1:y2, x1:x2], (self.crop_size, self.crop_size))
        crop_d = cv2.resize(depth[y1:y2, x1:x2], (self.crop_size, self.crop_size))

        crop_rgb = crop_rgb.astype(np.float32) / 255.0
        crop_d = crop_d.astype(np.float32)
        if crop_d.max() > 0:
            crop_d /= crop_d.max()

        rgbd = np.concatenate([crop_rgb, crop_d[..., None]], axis=-1)
        return torch.from_numpy(rgbd).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _extract_features(self, rgbd: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(rgbd)

    def _generate_hypotheses(
        self, R_init: np.ndarray, t_init: np.ndarray, n: int
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        from scipy.spatial.transform import Rotation

        hypotheses = [(R_init, t_init)]
        for _ in range(n - 1):
            angle_perturb = np.random.randn(3) * 15.0
            t_perturb = np.random.randn(3) * 0.02

            R_delta = Rotation.from_euler("ZYX", angle_perturb, degrees=True).as_matrix()
            R_new = R_delta @ R_init
            t_new = t_init + t_perturb

            hypotheses.append((R_new, t_new))

        return hypotheses

    def _render_hypothesis(
        self,
        R: np.ndarray,
        t: np.ndarray,
        camera_k: np.ndarray,
        bbox: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None,
        class_id: int,
    ) -> torch.Tensor:
        """Render a synthetic RGBD crop for the given pose hypothesis.

        Uses point cloud projection as a lightweight alternative to full mesh rendering.
        """
        rendered = np.zeros((self.crop_size, self.crop_size, 4), dtype=np.float32)

        if mesh_db and class_id in mesh_db:
            points = mesh_db[class_id]
            transformed = (R @ points.T).T + t
            projected = camera_k @ transformed.T
            projected = projected[:2] / (projected[2:3] + 1e-8)

            x1, y1, x2, y2 = bbox.astype(int)
            w, h = x2 - x1, y2 - y1
            if w > 0 and h > 0:
                px = ((projected[0] - x1) / w * self.crop_size).astype(int)
                py = ((projected[1] - y1) / h * self.crop_size).astype(int)
                valid = (px >= 0) & (px < self.crop_size) & (py >= 0) & (py < self.crop_size)
                rendered[py[valid], px[valid], :3] = 0.5
                rendered[py[valid], px[valid], 3] = transformed[valid, 2] / (transformed[:, 2].max() + 1e-8)

        return torch.from_numpy(rendered).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _apply_delta(
        self, R: np.ndarray, t: np.ndarray, delta: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial.transform import Rotation

        dq = delta[:4]
        dq = dq / (np.linalg.norm(dq) + 1e-8)
        dt = delta[4:7]

        R_delta = Rotation.from_quat([dq[1], dq[2], dq[3], dq[0]]).as_matrix()
        R_new = R_delta @ R
        t_new = t + dt

        return R_new, t_new

    @staticmethod
    def _bbox_to_mask(bbox: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        x1, y1, x2, y2 = bbox.astype(int)
        mask[max(0, y1):min(shape[0], y2), max(0, x1):min(shape[1], x2)] = 1
        return mask
