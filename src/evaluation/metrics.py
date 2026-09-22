"""Evaluation metrics for hand-object 6D pose estimation.

Hand metrics: MPJPE, PA-MPJPE, PCK, AUC (per-joint and average)
Object metrics: ADD, ADD-S, rotation error, translation error
Combined: grasp accuracy, contact precision/recall
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


# ── Hand pose metrics ──

@dataclass
class HandEvalResult:
    """Evaluation result for one hand pose prediction."""

    mpjpe: float  # mm
    pa_mpjpe: float  # mm (Procrustes-aligned)
    pck: dict[float, float]  # threshold -> accuracy
    per_joint_error: np.ndarray  # (21,) mm


class HandPoseMetrics:
    """Computes standard 3D hand pose evaluation metrics."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.pck_thresholds = self.config.get("pck_thresholds", [0.02, 0.05])

    def compute_mpjpe(
        self, pred: np.ndarray, gt: np.ndarray
    ) -> float:
        """Mean Per Joint Position Error in mm."""
        errors = np.linalg.norm(pred - gt, axis=1)
        return float(np.mean(errors)) * 1000.0

    def compute_pa_mpjpe(
        self, pred: np.ndarray, gt: np.ndarray
    ) -> float:
        """Procrustes-Aligned MPJPE — removes global rigid alignment."""
        aligned = self._procrustes_align(pred, gt)
        errors = np.linalg.norm(aligned - gt, axis=1)
        return float(np.mean(errors)) * 1000.0

    def compute_pck(
        self, pred: np.ndarray, gt: np.ndarray, threshold: float = 0.05
    ) -> float:
        """Percentage of Correct Keypoints within threshold (meters)."""
        errors = np.linalg.norm(pred - gt, axis=1)
        return float(np.mean(errors < threshold))

    def compute_auc(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        min_thresh: float = 0.0,
        max_thresh: float = 0.05,
        steps: int = 50,
    ) -> float:
        """Area Under the PCK-threshold Curve."""
        errors = np.linalg.norm(pred - gt, axis=1)
        thresholds = np.linspace(min_thresh, max_thresh, steps)
        accuracies = [float(np.mean(errors < th)) for th in thresholds]
        return float(np.trapezoid(accuracies, thresholds) / (max_thresh - min_thresh))

    def evaluate_single(
        self, pred: np.ndarray, gt: np.ndarray
    ) -> HandEvalResult:
        mpjpe = self.compute_mpjpe(pred, gt)
        pa_mpjpe = self.compute_pa_mpjpe(pred, gt)
        pck = {th: self.compute_pck(pred, gt, th) for th in self.pck_thresholds}
        per_joint = np.linalg.norm(pred - gt, axis=1) * 1000.0
        return HandEvalResult(
            mpjpe=mpjpe,
            pa_mpjpe=pa_mpjpe,
            pck=pck,
            per_joint_error=per_joint,
        )

    def evaluate_batch(
        self, results: list[HandEvalResult]
    ) -> dict[str, float]:
        if not results:
            return {}
        mpjpes = [r.mpjpe for r in results]
        pa_mpjpes = [r.pa_mpjpe for r in results]
        out = {
            "mpjpe_mean": float(np.mean(mpjpes)),
            "mpjpe_median": float(np.median(mpjpes)),
            "pa_mpjpe_mean": float(np.mean(pa_mpjpes)),
            "pa_mpjpe_median": float(np.median(pa_mpjpes)),
            "num_samples": len(results),
        }
        for th in self.pck_thresholds:
            pcks = [r.pck.get(th, 0.0) for r in results]
            out[f"pck@{th:.3f}"] = float(np.mean(pcks))

        all_per_joint = np.stack([r.per_joint_error for r in results])
        per_joint_mean = np.mean(all_per_joint, axis=0)
        for j in range(21):
            out[f"joint_{j}_error_mm"] = float(per_joint_mean[j])
        return out

    @staticmethod
    def _procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        mu_p = pred.mean(axis=0)
        mu_g = gt.mean(axis=0)
        p_c = pred - mu_p
        g_c = gt - mu_g
        H = p_c.T @ g_c
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        S = np.eye(3)
        if d < 0:
            S[2, 2] = -1
        R = Vt.T @ S @ U.T
        scale = np.trace(g_c.T @ (R @ p_c.T).T) / np.trace(p_c.T @ p_c)
        aligned = scale * (R @ p_c.T).T + mu_g
        return aligned


# ── Object pose metrics ──

@dataclass
class ObjectEvalResult:
    """Evaluation result for one object pose prediction."""

    object_id: int
    add: float
    add_s: float
    rotation_error: float  # degrees
    translation_error: float  # meters
    is_correct_add: bool
    is_correct_add_s: bool


class ObjectPoseMetrics:
    """Computes standard 6D object pose evaluation metrics."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.add_threshold = self.config.get("add_threshold", 0.1)
        self.add_s_threshold = self.config.get("add_s_threshold", 0.1)

    def compute_add(
        self, model_points: np.ndarray,
        R_pred: np.ndarray, t_pred: np.ndarray,
        R_gt: np.ndarray, t_gt: np.ndarray,
    ) -> float:
        pred = (R_pred @ model_points.T).T + t_pred.flatten()
        gt = (R_gt @ model_points.T).T + t_gt.flatten()
        return float(np.mean(np.linalg.norm(pred - gt, axis=1)))

    def compute_add_s(
        self, model_points: np.ndarray,
        R_pred: np.ndarray, t_pred: np.ndarray,
        R_gt: np.ndarray, t_gt: np.ndarray,
    ) -> float:
        pred = (R_pred @ model_points.T).T + t_pred.flatten()
        gt = (R_gt @ model_points.T).T + t_gt.flatten()
        tree = cKDTree(gt)
        distances, _ = tree.query(pred)
        return float(np.mean(distances))

    def compute_rotation_error(self, R_pred: np.ndarray, R_gt: np.ndarray) -> float:
        R_diff = R_pred @ R_gt.T
        trace = np.clip((np.trace(R_diff) - 1) / 2, -1, 1)
        return float(np.degrees(np.arccos(trace)))

    def compute_translation_error(self, t_pred: np.ndarray, t_gt: np.ndarray) -> float:
        return float(np.linalg.norm(t_pred.flatten() - t_gt.flatten()))

    def evaluate_single(
        self, model_points: np.ndarray,
        R_pred: np.ndarray, t_pred: np.ndarray,
        R_gt: np.ndarray, t_gt: np.ndarray,
        object_id: int = 0, diameter: float | None = None,
    ) -> ObjectEvalResult:
        add = self.compute_add(model_points, R_pred, t_pred, R_gt, t_gt)
        add_s = self.compute_add_s(model_points, R_pred, t_pred, R_gt, t_gt)
        rot_err = self.compute_rotation_error(R_pred, R_gt)
        trans_err = self.compute_translation_error(t_pred, t_gt)
        threshold = diameter * self.add_threshold if diameter else self.add_threshold
        threshold_s = diameter * self.add_s_threshold if diameter else self.add_s_threshold
        return ObjectEvalResult(
            object_id=object_id, add=add, add_s=add_s,
            rotation_error=rot_err, translation_error=trans_err,
            is_correct_add=add < threshold, is_correct_add_s=add_s < threshold_s,
        )

    def evaluate_batch(self, results: list[ObjectEvalResult]) -> dict[str, float]:
        if not results:
            return {}
        n = len(results)
        return {
            "add_mean": float(np.mean([r.add for r in results])),
            "add_s_mean": float(np.mean([r.add_s for r in results])),
            "rotation_error_mean": float(np.mean([r.rotation_error for r in results])),
            "translation_error_mean": float(np.mean([r.translation_error for r in results])),
            "precision_add": sum(1 for r in results if r.is_correct_add) / n,
            "precision_add_s": sum(1 for r in results if r.is_correct_add_s) / n,
            "num_samples": n,
        }

    @staticmethod
    def compute_model_diameter(points: np.ndarray) -> float:
        if len(points) > 1000:
            idx = np.random.choice(len(points), 1000, replace=False)
            points = points[idx]
        dists = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        return float(dists.max())
