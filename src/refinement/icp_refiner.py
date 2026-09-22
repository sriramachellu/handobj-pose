"""ICP-based pose refinement using Open3D.

Refines an initial 6D pose estimate by aligning the observed depth
point cloud against the object's CAD model point cloud using
Iterative Closest Point (ICP).
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)


class ICPRefiner:
    """Pose refinement using point-to-point and point-to-plane ICP."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.max_iterations = self.config.get("max_iterations", 50)
        self.tolerance = self.config.get("tolerance", 1e-6)
        self.max_correspondence_distance = self.config.get("max_correspondence_distance", 0.02)
        self.voxel_size = self.config.get("voxel_size", 0.005)

    def refine(
        self,
        source_points: np.ndarray,
        target_points: np.ndarray,
        init_transform: np.ndarray,
        method: Literal["point_to_point", "point_to_plane"] = "point_to_plane",
    ) -> tuple[np.ndarray, float, bool]:
        """Refine pose using ICP alignment.

        Args:
            source_points: Nx3 model points.
            target_points: Mx3 observed (scene) points.
            init_transform: 4x4 initial transformation matrix.
            method: ICP variant to use.

        Returns:
            (4x4 refined transform, fitness score, converged flag)
        """
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(source_points.astype(np.float64))

        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_points.astype(np.float64))

        source_pcd = source_pcd.voxel_down_sample(self.voxel_size)
        target_pcd = target_pcd.voxel_down_sample(self.voxel_size)

        if method == "point_to_plane":
            source_pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 4, max_nn=30
                )
            )
            target_pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 4, max_nn=30
                )
            )
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        else:
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=self.max_iterations,
            relative_fitness=self.tolerance,
            relative_rmse=self.tolerance,
        )

        result = o3d.pipelines.registration.registration_icp(
            source_pcd,
            target_pcd,
            self.max_correspondence_distance,
            init_transform.astype(np.float64),
            estimation,
            criteria,
        )

        converged = result.fitness > 0.3
        logger.debug(
            "ICP %s: fitness=%.4f, inlier_rmse=%.6f, converged=%s",
            method, result.fitness, result.inlier_rmse, converged,
        )

        return np.array(result.transformation), result.fitness, converged

    def refine_colored(
        self,
        source_points: np.ndarray,
        source_colors: np.ndarray,
        target_points: np.ndarray,
        target_colors: np.ndarray,
        init_transform: np.ndarray,
    ) -> tuple[np.ndarray, float, bool]:
        """Colored ICP refinement using both geometry and color information."""
        source_pcd = o3d.geometry.PointCloud()
        source_pcd.points = o3d.utility.Vector3dVector(source_points.astype(np.float64))
        source_pcd.colors = o3d.utility.Vector3dVector(source_colors.astype(np.float64))

        target_pcd = o3d.geometry.PointCloud()
        target_pcd.points = o3d.utility.Vector3dVector(target_points.astype(np.float64))
        target_pcd.colors = o3d.utility.Vector3dVector(target_colors.astype(np.float64))

        source_pcd = source_pcd.voxel_down_sample(self.voxel_size)
        target_pcd = target_pcd.voxel_down_sample(self.voxel_size)
        source_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 4, max_nn=30)
        )
        target_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 4, max_nn=30)
        )

        result = o3d.pipelines.registration.registration_colored_icp(
            source_pcd,
            target_pcd,
            self.voxel_size,
            init_transform.astype(np.float64),
            o3d.pipelines.registration.TransformationEstimationForColoredICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=self.max_iterations,
                relative_fitness=self.tolerance,
                relative_rmse=self.tolerance,
            ),
        )

        converged = result.fitness > 0.3
        return np.array(result.transformation), result.fitness, converged

    def multi_scale_refine(
        self,
        source_points: np.ndarray,
        target_points: np.ndarray,
        init_transform: np.ndarray,
        voxel_scales: list[float] | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Coarse-to-fine ICP refinement at multiple voxel resolutions."""
        if voxel_scales is None:
            voxel_scales = [self.voxel_size * 4, self.voxel_size * 2, self.voxel_size]

        current_transform = init_transform.copy()
        fitness = 0.0
        converged = False

        for scale in voxel_scales:
            source_pcd = o3d.geometry.PointCloud()
            source_pcd.points = o3d.utility.Vector3dVector(source_points.astype(np.float64))
            target_pcd = o3d.geometry.PointCloud()
            target_pcd.points = o3d.utility.Vector3dVector(target_points.astype(np.float64))

            source_down = source_pcd.voxel_down_sample(scale)
            target_down = target_pcd.voxel_down_sample(scale)
            source_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=scale * 4, max_nn=30)
            )
            target_down.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=scale * 4, max_nn=30)
            )

            result = o3d.pipelines.registration.registration_icp(
                source_down,
                target_down,
                scale * 3,
                current_transform.astype(np.float64),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    max_iteration=self.max_iterations,
                ),
            )

            current_transform = np.array(result.transformation)
            fitness = result.fitness
            converged = fitness > 0.3

            logger.debug("Multi-scale ICP at voxel=%.4f: fitness=%.4f", scale, fitness)

        return current_transform, fitness, converged

    @staticmethod
    def depth_to_pointcloud(
        depth: np.ndarray,
        camera_k: np.ndarray,
        mask: np.ndarray | None = None,
        depth_scale: float = 1000.0,
    ) -> np.ndarray:
        """Convert depth image to 3D point cloud using camera intrinsics."""
        h, w = depth.shape[:2]
        fx, fy = camera_k[0, 0], camera_k[1, 1]
        cx, cy = camera_k[0, 2], camera_k[1, 2]

        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth.astype(np.float64) / depth_scale

        if mask is not None:
            valid = (z > 0) & (mask > 0)
        else:
            valid = z > 0

        u, v, z = u[valid], v[valid], z[valid]

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        return np.stack([x, y, z], axis=-1)
