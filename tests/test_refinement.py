"""Tests for ICP refinement and CUDA point cloud operations."""

import numpy as np
import pytest

from src.refinement.icp_refiner import ICPRefiner


class TestICPRefiner:
    def test_depth_to_pointcloud(self):
        camera_k = np.array([
            [500, 0, 320],
            [0, 500, 240],
            [0, 0, 1],
        ], dtype=np.float64)

        depth = np.ones((480, 640), dtype=np.float64) * 1000  # 1m in mm
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[200:300, 200:400] = 1

        points = ICPRefiner.depth_to_pointcloud(depth, camera_k, mask, depth_scale=1000.0)
        assert points.shape[1] == 3
        assert len(points) > 0

        # z should be ~1.0m
        np.testing.assert_allclose(points[:, 2], 1.0, atol=1e-6)

    def test_depth_to_pointcloud_no_mask(self):
        camera_k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
        depth = np.ones((10, 10), dtype=np.float64) * 500
        points = ICPRefiner.depth_to_pointcloud(depth, camera_k, depth_scale=1000.0)
        assert points.shape[1] == 3
        assert len(points) == 100

    def test_identity_icp(self):
        refiner = ICPRefiner({"max_iterations": 30, "tolerance": 1e-8})

        np.random.seed(42)
        source = np.random.randn(500, 3) * 0.1

        init_T = np.eye(4)
        refined_T, fitness, converged = refiner.refine(
            source, source, init_T, method="point_to_point"
        )
        np.testing.assert_array_almost_equal(refined_T, np.eye(4), decimal=2)


class TestCUDAOps:
    def test_cpu_fallback_depth_to_pointcloud(self):
        from src.cuda.cuda_ops import CUDAPointCloudOps
        ops = CUDAPointCloudOps()

        camera_k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        depth = np.ones((48, 64), dtype=np.float32) * 1000
        points = ops.depth_to_pointcloud(depth, camera_k, depth_scale=1000.0)
        assert points.shape[1] == 3
        assert len(points) > 0

    def test_cpu_fallback_transform(self):
        from src.cuda.cuda_ops import CUDAPointCloudOps
        ops = CUDAPointCloudOps()

        points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        R = np.eye(3)
        t = np.array([1, 2, 3])
        result = ops.transform_points(points, R, t)
        expected = points + t
        np.testing.assert_array_almost_equal(result, expected)

    def test_cpu_fallback_correspondences(self):
        from src.cuda.cuda_ops import CUDAPointCloudOps
        ops = CUDAPointCloudOps()

        source = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        target = np.array([[0.01, 0, 0], [1.01, 0, 0]], dtype=np.float32)
        indices, distances = ops.find_correspondences(source, target, max_distance=0.1)
        assert indices[0] == 0
        assert indices[1] == 1
