"""Base pose estimator interface and result data structure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from src.detection.detector import Detection


@dataclass
class PoseResult:
    """6D pose estimation result for a single object."""

    rotation: np.ndarray  # 3x3 rotation matrix
    translation: np.ndarray  # 3x1 translation vector (meters)
    detection: Detection
    score: float = 0.0
    object_id: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def transform_4x4(self) -> np.ndarray:
        """Return 4x4 homogeneous transformation matrix."""
        T = np.eye(4)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.translation.flatten()
        return T

    @property
    def euler_angles(self) -> np.ndarray:
        """Return rotation as ZYX Euler angles in degrees."""
        from scipy.spatial.transform import Rotation
        return Rotation.from_matrix(self.rotation).as_euler("ZYX", degrees=True)

    @property
    def quaternion(self) -> np.ndarray:
        """Return rotation as [w, x, y, z] quaternion."""
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(self.rotation).as_quat()  # [x, y, z, w]
        return np.array([q[3], q[0], q[1], q[2]])


class PoseEstimator(ABC):
    """Abstract base class for 6D pose estimation."""

    @abstractmethod
    def load_model(self, model_path: str, device: str = "cuda:0") -> None:
        ...

    @abstractmethod
    def estimate(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        detections: list[Detection],
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None = None,
    ) -> list[PoseResult]:
        """Estimate 6D pose for each detection.

        Args:
            rgb: H x W x 3 color image.
            depth: H x W depth map in meters.
            detections: List of object detections.
            camera_k: 3x3 camera intrinsic matrix.
            mesh_db: Optional mapping from class_id to Nx3 model point cloud.

        Returns:
            List of PoseResult, one per detection.
        """
        ...

    def estimate_from_depth(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        camera_k: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate initial pose from depth + mask using PCA on the point cloud.

        Returns (3x3 rotation, 3x1 translation).
        """
        v, u = np.where(mask > 0)
        if len(v) < 10:
            return np.eye(3), np.zeros(3)

        z = depth[v, u]
        valid = z > 0
        v, u, z = v[valid], u[valid], z[valid]
        if len(z) < 10:
            return np.eye(3), np.zeros(3)

        fx, fy = camera_k[0, 0], camera_k[1, 1]
        cx, cy = camera_k[0, 2], camera_k[1, 2]

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        points = np.stack([x, y, z], axis=-1)

        centroid = points.mean(axis=0)
        centered = points - centroid

        cov = centered.T @ centered / len(centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        rotation = eigvecs[:, order]

        if np.linalg.det(rotation) < 0:
            rotation[:, -1] *= -1

        return rotation, centroid
