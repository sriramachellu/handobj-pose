"""Python bindings for CUDA-accelerated point cloud operations.

Wraps custom CUDA kernels via CuPy for GPU-parallel depth processing,
point cloud generation, and ICP correspondence search.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_CUDA_AVAILABLE = False
try:
    import cupy as cp
    _CUDA_AVAILABLE = True
except ImportError:
    logger.warning("CuPy not available — falling back to CPU implementations")


KERNEL_DIR = Path(__file__).parent / "kernels"


def _load_kernel(filename: str) -> str:
    path = KERNEL_DIR / filename
    return path.read_text()


class CUDAPointCloudOps:
    """GPU-accelerated point cloud operations using custom CUDA kernels."""

    def __init__(self):
        self._kernels_loaded = False
        self._modules: dict = {}

        if _CUDA_AVAILABLE:
            self._load_kernels()

    def _load_kernels(self) -> None:
        try:
            pcd_source = _load_kernel("point_cloud_ops.cu")
            self._modules["pcd"] = cp.RawModule(code=pcd_source)

            depth_source = _load_kernel("depth_processing.cu")
            self._modules["depth"] = cp.RawModule(code=depth_source)

            # RawModule compiles lazily; look up a kernel from each module now so a
            # compile error triggers the CPU fallback instead of crashing on first use.
            self._modules["pcd"].get_function("transform_points_kernel")
            self._modules["depth"].get_function("bilateral_filter_depth_kernel")

            self._kernels_loaded = True
            logger.info("CUDA kernels loaded successfully")
        except Exception as e:
            logger.warning("Failed to compile CUDA kernels: %s", e)
            self._kernels_loaded = False

    @property
    def is_available(self) -> bool:
        return _CUDA_AVAILABLE and self._kernels_loaded

    def depth_to_pointcloud(
        self,
        depth: np.ndarray,
        camera_k: np.ndarray,
        mask: np.ndarray | None = None,
        depth_scale: float = 1000.0,
        min_depth: float = 0.1,
        max_depth: float = 2.0,
    ) -> np.ndarray:
        """Convert depth image to 3D point cloud on GPU."""
        if not self.is_available:
            return self._depth_to_pointcloud_cpu(depth, camera_k, mask, depth_scale, min_depth, max_depth)

        h, w = depth.shape[:2]
        fx, fy = float(camera_k[0, 0]), float(camera_k[1, 1])
        cx, cy = float(camera_k[0, 2]), float(camera_k[1, 2])

        d_depth = cp.asarray(depth.astype(np.float32))
        d_mask = cp.asarray(mask.astype(np.uint8)) if mask is not None else None
        d_points = cp.zeros((h * w, 3), dtype=cp.float32)
        d_count = cp.zeros(1, dtype=cp.int32)

        kernel = self._modules["pcd"].get_function("depth_to_pointcloud_kernel")
        block = (256,)
        grid = ((h * w + 255) // 256,)

        kernel(
            grid, block,
            (d_depth, d_mask if d_mask is not None else cp.array([], dtype=cp.uint8),
             d_points, d_count,
             cp.float32(fx), cp.float32(fy),
             cp.float32(cx), cp.float32(cy),
             cp.float32(depth_scale),
             cp.float32(min_depth), cp.float32(max_depth),
             cp.int32(w), cp.int32(h)),
        )

        count = int(d_count.get()[0])
        return cp.asnumpy(d_points[:count])

    def transform_points(
        self, points: np.ndarray, rotation: np.ndarray, translation: np.ndarray
    ) -> np.ndarray:
        """Apply rigid transformation to points on GPU."""
        if not self.is_available:
            return (rotation @ points.T).T + translation

        n = len(points)
        d_in = cp.asarray(points.astype(np.float32))
        d_out = cp.zeros_like(d_in)
        d_rot = cp.asarray(rotation.astype(np.float32).flatten())
        d_trans = cp.asarray(translation.astype(np.float32).flatten())

        kernel = self._modules["pcd"].get_function("transform_points_kernel")
        block = (256,)
        grid = ((n + 255) // 256,)
        kernel(grid, block, (d_in, d_out, d_rot, d_trans, cp.int32(n)))

        return cp.asnumpy(d_out)

    def find_correspondences(
        self,
        source: np.ndarray,
        target: np.ndarray,
        max_distance: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find nearest-neighbor correspondences on GPU."""
        if not self.is_available:
            return self._find_correspondences_cpu(source, target, max_distance)

        n_src, n_tgt = len(source), len(target)
        d_src = cp.asarray(source.astype(np.float32))
        d_tgt = cp.asarray(target.astype(np.float32))
        d_indices = cp.full(n_src, -1, dtype=cp.int32)
        d_distances = cp.full(n_src, max_distance * max_distance, dtype=cp.float32)

        kernel = self._modules["pcd"].get_function("nearest_neighbor_kernel")
        block = (256,)
        grid = ((n_src + 255) // 256,)
        kernel(
            grid, block,
            (d_src, d_tgt, d_indices, d_distances,
             cp.int32(n_src), cp.int32(n_tgt),
             cp.float32(max_distance * max_distance)),
        )

        return cp.asnumpy(d_indices), cp.asnumpy(d_distances)

    def bilateral_filter_depth(
        self,
        depth: np.ndarray,
        kernel_radius: int = 3,
        sigma_spatial: float = 3.0,
        sigma_depth: float = 0.05,
    ) -> np.ndarray:
        """Apply bilateral filter to depth image on GPU."""
        if not self.is_available:
            return self._bilateral_filter_cpu(depth, kernel_radius, sigma_spatial, sigma_depth)

        h, w = depth.shape[:2]
        d_in = cp.asarray(depth.astype(np.float32))
        d_out = cp.zeros_like(d_in)

        kernel = self._modules["depth"].get_function("bilateral_filter_depth_kernel")
        block = (16, 16)
        grid = ((w + 15) // 16, (h + 15) // 16)
        kernel(
            grid, block,
            (d_in, d_out, cp.int32(w), cp.int32(h),
             cp.int32(kernel_radius),
             cp.float32(sigma_spatial), cp.float32(sigma_depth)),
        )

        return cp.asnumpy(d_out)

    def detect_depth_edges(
        self, depth: np.ndarray, threshold: float = 0.02
    ) -> np.ndarray:
        """Detect depth discontinuities on GPU."""
        if not self.is_available:
            return self._detect_edges_cpu(depth, threshold)

        h, w = depth.shape[:2]
        d_depth = cp.asarray(depth.astype(np.float32))
        d_edges = cp.zeros((h, w), dtype=cp.uint8)

        kernel = self._modules["depth"].get_function("depth_edge_detection_kernel")
        block = (16, 16)
        grid = ((w + 15) // 16, (h + 15) // 16)
        kernel(grid, block, (d_depth, d_edges, cp.int32(w), cp.int32(h), cp.float32(threshold)))

        return cp.asnumpy(d_edges)

    # -- CPU fallbacks --

    @staticmethod
    def _depth_to_pointcloud_cpu(
        depth: np.ndarray,
        camera_k: np.ndarray,
        mask: np.ndarray | None,
        depth_scale: float,
        min_depth: float,
        max_depth: float,
    ) -> np.ndarray:
        h, w = depth.shape[:2]
        fx, fy = camera_k[0, 0], camera_k[1, 1]
        cx, cy = camera_k[0, 2], camera_k[1, 2]
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth.astype(np.float64) / depth_scale
        valid = (z > min_depth) & (z < max_depth)
        if mask is not None:
            valid &= mask > 0
        x = (u[valid] - cx) * z[valid] / fx
        y = (v[valid] - cy) * z[valid] / fy
        return np.stack([x, y, z[valid]], axis=-1)

    @staticmethod
    def _find_correspondences_cpu(
        source: np.ndarray, target: np.ndarray, max_distance: float
    ) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial import cKDTree
        tree = cKDTree(target)
        distances, indices = tree.query(source)
        mask = distances > max_distance
        indices[mask] = -1
        distances[mask] = max_distance * max_distance
        return indices, distances

    @staticmethod
    def _bilateral_filter_cpu(
        depth: np.ndarray, kernel_radius: int, sigma_s: float, sigma_d: float
    ) -> np.ndarray:
        import cv2
        d = int(kernel_radius * 2 + 1)
        depth_f = depth.astype(np.float32)
        return cv2.bilateralFilter(depth_f, d, sigma_d * 1000, sigma_s)

    @staticmethod
    def _detect_edges_cpu(depth: np.ndarray, threshold: float) -> np.ndarray:
        import cv2
        depth_f = depth.astype(np.float32)
        dx = cv2.Sobel(depth_f, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(depth_f, cv2.CV_32F, 0, 1, ksize=3)
        gradient = np.sqrt(dx**2 + dy**2)
        return (gradient > threshold * depth_f).astype(np.uint8)
