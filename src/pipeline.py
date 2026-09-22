"""End-to-end hand-object 6D pose estimation pipeline.

Orchestrates hand detection, object detection, hand 3D pose estimation,
object 6D pose estimation, ICP refinement, grasp analysis, and tracking
into a single configurable inference pipeline for RGB-D frames.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from src.cuda.cuda_ops import CUDAPointCloudOps
from src.detection.detector import Detection, Detector
from src.detection.hand_detector import HandDetection, HandDetector
from src.detection.mask_rcnn_detector import MaskRCNNDetector
from src.detection.yolov8_detector import YOLOv8Detector
from src.pose.cosypose import CosyPoseEstimator
from src.pose.foundation_pose import FoundationPoseEstimator
from src.pose.grasp_analyzer import GraspAnalyzer, GraspResult
from src.pose.hand_pose import HandPose3D, HandPoseEstimator
from src.pose.megapose import MegaPoseEstimator
from src.pose.pose_estimator import PoseEstimator, PoseResult
from src.refinement.icp_refiner import ICPRefiner
from src.tracking.kalman_tracker import KalmanPoseTracker, TrackedObject
from src.visualization.visualizer import PoseVisualizer

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Complete pipeline output for a single frame."""

    hand_detections: list[HandDetection] = field(default_factory=list)
    hand_poses: list[HandPose3D] = field(default_factory=list)
    object_detections: list[Detection] = field(default_factory=list)
    object_poses: list[PoseResult] = field(default_factory=list)
    refined_poses: list[PoseResult] = field(default_factory=list)
    grasp_results: list[GraspResult] = field(default_factory=list)
    tracks: list[TrackedObject] = field(default_factory=list)
    visualization: np.ndarray | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def detections(self) -> list[Detection]:
        return self.object_detections

    @property
    def poses(self) -> list[PoseResult]:
        return self.object_poses


class HandObjectPipeline:
    """Configurable hand-object 6D pose estimation pipeline.

    Stages:
        1. Hand detection (MediaPipe) + Object detection (YOLOv8)
        2. Hand 3D pose estimation (depth lifting + refinement)
        3. Object 6D pose estimation (FoundationPose/CosyPose/MegaPose)
        4. ICP pose refinement using depth data
        5. Grasp analysis (type classification + contact detection)
        6. Multi-object tracking with Kalman filter
        7. Visualization overlay
    """

    DETECTORS = {
        "yolov8": YOLOv8Detector,
        "mask_rcnn": MaskRCNNDetector,
    }

    POSE_ESTIMATORS = {
        "foundation_pose": FoundationPoseEstimator,
        "cosypose": CosyPoseEstimator,
        "megapose": MegaPoseEstimator,
    }

    def __init__(self, config_path: str | None = None, config: dict | None = None):
        if config_path:
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        elif config:
            self.config = config
        else:
            self.config = {}

        pipeline_cfg = self.config.get("pipeline", {})
        self.device = pipeline_cfg.get("device", "cuda:0")
        self.use_icp = pipeline_cfg.get("use_icp_refinement", True)
        self.use_tracking = pipeline_cfg.get("use_tracking", True)
        self.use_grasp = pipeline_cfg.get("use_grasp_analysis", True)

        det_name = pipeline_cfg.get("object_detector", "yolov8")
        pose_name = pipeline_cfg.get("pose_estimator", "foundation_pose")

        hand_cfg = self.config.get("hand_detection", {}).get("mediapipe", {})
        det_cfg = self.config.get("object_detection", {}).get(det_name, {})
        pose_cfg = self.config.get("object_pose", {}).get(pose_name, {})
        hand_pose_cfg = self.config.get("hand_pose", {})
        grasp_cfg = self.config.get("grasp_analysis", {})
        refine_cfg = self.config.get("refinement", {}).get("icp", {})
        track_cfg = self.config.get("tracking", {}).get("kalman", {})
        vis_cfg = self.config.get("visualization", {})

        self.hand_detector = HandDetector(hand_cfg)
        self.object_detector: Detector = self.DETECTORS[det_name](det_cfg)
        self.hand_pose_estimator = HandPoseEstimator(hand_pose_cfg)
        self.object_pose_estimator: PoseEstimator = self.POSE_ESTIMATORS[pose_name](pose_cfg)
        self.grasp_analyzer = GraspAnalyzer(grasp_cfg)
        self.icp_refiner = ICPRefiner(refine_cfg)
        self.tracker = KalmanPoseTracker(track_cfg)
        self.visualizer = PoseVisualizer(vis_cfg)
        self.cuda_ops = CUDAPointCloudOps()

        self.mesh_db: dict[int, np.ndarray] = {}
        self.camera_k: np.ndarray | None = None

        depth_cfg = self.config.get("refinement", {}).get("depth", {})
        self.depth_scale = depth_cfg.get("depth_scale", 1000.0)
        self.min_depth = depth_cfg.get("min_depth", 0.1)
        self.max_depth = depth_cfg.get("max_depth", 2.0)

    def setup(
        self,
        camera_k: np.ndarray | None = None,
        mesh_db: dict[int, np.ndarray] | None = None,
    ) -> None:
        cam_cfg = self.config.get("camera", {})
        if camera_k is not None:
            self.camera_k = camera_k
        elif cam_cfg:
            self.camera_k = np.array([
                [cam_cfg["fx"], 0, cam_cfg["cx"]],
                [0, cam_cfg["fy"], cam_cfg["cy"]],
                [0, 0, 1],
            ])

        if mesh_db:
            self.mesh_db = mesh_db

        self.hand_detector.load_model()
        self.hand_pose_estimator.load_model(self.device)
        self.grasp_analyzer.load_model(self.device)

        det_name = self.config.get("pipeline", {}).get("object_detector", "yolov8")
        det_cfg = self.config.get("object_detection", {}).get(det_name, {})
        weights = det_cfg.get("model", "yolov8x-seg.pt")
        self.object_detector.load_model(weights, self.device)
        self.object_detector.warmup()

        pose_name = self.config.get("pipeline", {}).get("pose_estimator", "foundation_pose")
        pose_cfg = self.config.get("object_pose", {}).get(pose_name, {})
        pose_weights = pose_cfg.get("model_path", "")
        self.object_pose_estimator.load_model(pose_weights, self.device)

        logger.info("Hand-Object pipeline setup complete")

    def process_frame(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        visualize: bool = True,
    ) -> PipelineResult:
        timings: dict[str, float] = {}
        assert self.camera_k is not None, "Call setup() with camera intrinsics first"

        # Stage 1: Hand detection
        t0 = time.perf_counter()
        hand_dets = self.hand_detector.detect(rgb)
        timings["hand_detection_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 2: Object detection
        t0 = time.perf_counter()
        obj_dets = self.object_detector.detect(rgb, depth)
        timings["object_detection_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 3: Hand 3D pose
        t0 = time.perf_counter()
        hand_poses = []
        for hand in hand_dets:
            hp = self.hand_pose_estimator.estimate(
                hand.keypoints_2d, depth, self.camera_k,
                handedness=hand.handedness, depth_scale=self.depth_scale,
            )
            hand_poses.append(hp)
        timings["hand_pose_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 4: Object 6D pose
        t0 = time.perf_counter()
        obj_poses = self.object_pose_estimator.estimate(
            rgb, depth, obj_dets, self.camera_k, self.mesh_db
        )
        timings["object_pose_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 5: ICP refinement
        refined_poses = obj_poses
        if self.use_icp and len(obj_poses) > 0:
            t0 = time.perf_counter()
            refined_poses = self._refine_poses(obj_poses, depth)
            timings["icp_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 6: Grasp analysis
        grasp_results = []
        if self.use_grasp and hand_poses and refined_poses:
            t0 = time.perf_counter()
            for hp in hand_poses:
                for op in refined_poses:
                    obj_pts = self.mesh_db.get(op.detection.class_id)
                    if obj_pts is not None:
                        transformed = (op.rotation @ obj_pts.T).T + op.translation.flatten()
                        grasp = self.grasp_analyzer.analyze(
                            hp.joints_3d, transformed,
                            op.translation.flatten(),
                        )
                        grasp_results.append(grasp)
            timings["grasp_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 7: Tracking
        tracks: list[TrackedObject] = []
        if self.use_tracking:
            t0 = time.perf_counter()
            tracks = self.tracker.update(refined_poses)
            timings["tracking_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 8: Visualization
        vis = None
        if visualize:
            t0 = time.perf_counter()
            if hand_poses and refined_poses and grasp_results:
                vis = self.visualizer.draw_hand_object_interaction(
                    rgb, hand_poses[0], refined_poses,
                    grasp_results[0] if grasp_results else None,
                    self.camera_k, self.mesh_db,
                )
            elif hand_poses:
                vis = rgb.copy()
                for hp in hand_poses:
                    vis = self.visualizer.draw_hand_skeleton(vis, hp, self.camera_k)
            elif refined_poses:
                vis = self.visualizer.draw_poses(
                    rgb, refined_poses, self.camera_k, self.mesh_db
                )
            else:
                vis = rgb.copy()
            timings["visualization_ms"] = (time.perf_counter() - t0) * 1000

        timings["total_ms"] = sum(timings.values())
        timings["fps"] = 1000.0 / timings["total_ms"] if timings["total_ms"] > 0 else 0

        return PipelineResult(
            hand_detections=hand_dets,
            hand_poses=hand_poses,
            object_detections=obj_dets,
            object_poses=obj_poses,
            refined_poses=refined_poses,
            grasp_results=grasp_results,
            tracks=tracks,
            visualization=vis,
            timings=timings,
        )

    def _refine_poses(
        self, poses: list[PoseResult], depth: np.ndarray
    ) -> list[PoseResult]:
        refined: list[PoseResult] = []
        for pose in poses:
            mask = pose.detection.mask
            if mask is None:
                refined.append(pose)
                continue
            observed_points = self.cuda_ops.depth_to_pointcloud(
                depth, self.camera_k, mask, self.depth_scale, self.min_depth, self.max_depth
            )
            if len(observed_points) < 50:
                refined.append(pose)
                continue
            model_points = self.mesh_db.get(pose.detection.class_id)
            if model_points is None or len(model_points) < 50:
                refined.append(pose)
                continue
            init_T = pose.transform_4x4
            refined_T, fitness, converged = self.icp_refiner.multi_scale_refine(
                model_points, observed_points, init_T
            )
            if converged:
                refined.append(PoseResult(
                    rotation=refined_T[:3, :3],
                    translation=refined_T[:3, 3],
                    detection=pose.detection,
                    score=fitness,
                    object_id=pose.object_id,
                    metadata={**pose.metadata, "icp_fitness": fitness},
                ))
            else:
                refined.append(pose)
        return refined

    def reset_tracking(self) -> None:
        self.tracker.reset()
