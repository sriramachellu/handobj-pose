"""Demo: Hand-Object 6D Pose Estimation Pipeline.

Generates a synthetic hand-grasping-object scene with RGB-D data
and runs the full pipeline: hand detection -> hand 3D pose ->
object detection -> object 6D pose -> grasp analysis -> visualization.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.detector import Detection
from src.detection.hand_detector import HandDetector, HAND_BONES, FINGERTIP_IDS
from src.pose.hand_pose import HandPoseEstimator, HandPose3D
from src.pose.pose_estimator import PoseResult
from src.pose.grasp_analyzer import GraspAnalyzer, GraspType
from src.refinement.icp_refiner import ICPRefiner
from src.tracking.kalman_tracker import KalmanPoseTracker
from src.visualization.visualizer import PoseVisualizer
from src.cuda.cuda_ops import CUDAPointCloudOps
from src.evaluation.metrics import HandPoseMetrics, ObjectPoseMetrics

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("demo")


def make_camera_matrix() -> np.ndarray:
    return np.array([
        [617.343, 0, 320.0],
        [0, 617.343, 240.0],
        [0, 0, 1],
    ], dtype=np.float64)


def generate_hand_keypoints_3d(
    wrist_pos: np.ndarray,
    grasp_target: np.ndarray,
    curl_amount: float = 0.6,
) -> np.ndarray:
    """Generate 21 hand joint positions reaching toward a grasp target."""
    joints = np.zeros((21, 3), dtype=np.float32)
    joints[0] = wrist_pos

    reach_dir = grasp_target - wrist_pos
    reach_dist = np.linalg.norm(reach_dir)
    if reach_dist > 1e-6:
        reach_dir /= reach_dist

    up = np.array([0, -1, 0], dtype=np.float32)
    side = np.cross(reach_dir, up)
    side_n = np.linalg.norm(side)
    if side_n > 1e-6:
        side /= side_n
    else:
        side = np.array([1, 0, 0], dtype=np.float32)
    up = np.cross(side, reach_dir)

    finger_offsets = [
        side * -0.02 + up * 0.01,
        side * -0.01 + up * 0.005,
        side * 0.0,
        side * 0.01 + up * -0.005,
        side * 0.02 + up * -0.01,
    ]

    finger_lengths = [
        [0.035, 0.025, 0.020, 0.018],
        [0.08, 0.032, 0.020, 0.016],
        [0.075, 0.035, 0.023, 0.018],
        [0.07, 0.030, 0.020, 0.016],
        [0.065, 0.025, 0.018, 0.014],
    ]

    for f_idx in range(5):
        base_idx = 1 + f_idx * 4
        offset = finger_offsets[f_idx]
        lengths = finger_lengths[f_idx]
        base = wrist_pos + offset
        curl_dir = reach_dir.copy()
        curl_angle = curl_amount * np.pi * 0.5
        for j_idx in range(4):
            prog = (j_idx + 1) / 4.0
            angle = curl_angle * prog
            direction = curl_dir * np.cos(angle) + up * np.sin(angle) * 0.3
            direction /= max(np.linalg.norm(direction), 1e-8)
            if j_idx == 0:
                joints[base_idx] = base + direction * lengths[j_idx]
            else:
                joints[base_idx + j_idx] = (
                    joints[base_idx + j_idx - 1] + direction * lengths[j_idx]
                )
            base = joints[base_idx + j_idx]

    return joints


def generate_synthetic_scene() -> tuple[np.ndarray, np.ndarray, dict]:
    """Create a synthetic RGB-D scene with a hand grasping an object."""
    h, w = 480, 640
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    depth = np.zeros((h, w), dtype=np.uint16)

    K = make_camera_matrix()

    obj_center_3d = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    obj_radius = 0.035
    obj_height = 0.10
    obj_color = (30, 120, 220)

    n_obj_pts = 2000
    theta = np.random.uniform(0, 2 * np.pi, n_obj_pts)
    z_off = np.random.uniform(-obj_height / 2, obj_height / 2, n_obj_pts)
    obj_pts = np.column_stack([
        obj_center_3d[0] + obj_radius * np.cos(theta),
        obj_center_3d[1] + z_off,
        obj_center_3d[2] + obj_radius * np.sin(theta),
    ]).astype(np.float32)

    for pt in obj_pts:
        proj = K @ pt
        u, v = int(proj[0] / proj[2]), int(proj[1] / proj[2])
        if 0 <= u < w and 0 <= v < h:
            d = int(pt[2] * 1000)
            depth[v, u] = d
            cv2.circle(rgb, (u, v), 2, obj_color, -1)

    wrist_3d = np.array([-0.12, 0.02, 0.48], dtype=np.float32)
    hand_joints = generate_hand_keypoints_3d(wrist_3d, obj_center_3d, curl_amount=0.7)

    hand_2d = np.zeros((21, 2), dtype=np.float32)
    for i in range(21):
        pt = hand_joints[i]
        proj = K @ pt
        u, v = proj[0] / proj[2], proj[1] / proj[2]
        hand_2d[i] = [u, v]
        ui, vi = int(u), int(v)
        if 0 <= ui < w and 0 <= vi < h:
            d = int(pt[2] * 1000)
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    px, py = ui + dx, vi + dy
                    if 0 <= px < w and 0 <= py < h:
                        depth[py, px] = d

    skin_color = (140, 180, 230)
    for parent, child in HAND_BONES:
        p1 = tuple(hand_2d[parent].astype(int))
        p2 = tuple(hand_2d[child].astype(int))
        cv2.line(rgb, p1, p2, skin_color, 5)
    for i in range(21):
        pt = tuple(hand_2d[i].astype(int))
        cv2.circle(rgb, pt, 4, (200, 210, 230), -1)

    table_depth = int(0.55 * 1000)
    depth[depth == 0] = table_depth

    return rgb, depth, {
        "hand_joints_3d": hand_joints,
        "hand_joints_2d": hand_2d,
        "object_center": obj_center_3d,
        "object_points": obj_pts,
        "object_rotation": np.eye(3),
        "object_translation": obj_center_3d,
        "camera_matrix": K,
    }


def run_demo() -> None:
    output_dir = Path("outputs/demo")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Hand-Object 6D Pose Estimation Demo")
    logger.info("=" * 60)

    logger.info("Generating synthetic hand-object scene...")
    rgb, depth, scene = generate_synthetic_scene()
    K = scene["camera_matrix"]

    cv2.imwrite(str(output_dir / "01_rgb_input.png"), rgb)
    logger.info("Saved: 01_rgb_input.png")

    depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = cv2.applyColorMap(depth_vis.astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(output_dir / "02_depth_input.png"), depth_vis)
    logger.info("Saved: 02_depth_input.png")

    # Stage 1: Hand detection
    logger.info("\n--- Stage 1: Hand Detection ---")
    hand_detector = HandDetector({"max_num_hands": 2, "min_detection_confidence": 0.5})
    hand_detector.load_model()
    hand_dets = hand_detector.detect(rgb)
    logger.info(f"Detected {len(hand_dets)} hand(s)")

    vis_hands = rgb.copy()
    visualizer = PoseVisualizer()
    for hd in hand_dets:
        vis_hands = visualizer.draw_hand_bbox(vis_hands, hd)
        vis_hands = visualizer.draw_hand_skeleton(vis_hands, hd)
        logger.info(f"  {hd.handedness} hand, confidence={hd.confidence:.2f}")
    cv2.imwrite(str(output_dir / "03_hand_detection.png"), vis_hands)
    logger.info("Saved: 03_hand_detection.png")

    # Stage 2: Hand 3D pose
    logger.info("\n--- Stage 2: Hand 3D Pose Estimation ---")
    hand_pose_est = HandPoseEstimator()
    hand_pose_est.load_model("cpu")

    hand_poses = []
    for hd in hand_dets:
        hp = hand_pose_est.estimate(hd.keypoints_2d, depth, K, hd.handedness)
        hand_poses.append(hp)
        logger.info(f"  Wrist 3D: [{hp.wrist_pos[0]:.3f}, {hp.wrist_pos[1]:.3f}, {hp.wrist_pos[2]:.3f}]")
        logger.info(f"  Hand span: {hp.hand_span:.3f}m, confidence: {hp.confidence:.2f}")

    vis_3d = rgb.copy()
    for hp in hand_poses:
        vis_3d = visualizer.draw_hand_skeleton(vis_3d, hp, K)
    cv2.imwrite(str(output_dir / "04_hand_3d_pose.png"), vis_3d)
    logger.info("Saved: 04_hand_3d_pose.png")

    # Stage 3: Object detection (synthetic)
    logger.info("\n--- Stage 3: Object Detection ---")
    obj_pts = scene["object_points"]
    obj_center = scene["object_center"]

    obj_proj = K @ obj_pts.T
    obj_2d = (obj_proj[:2] / obj_proj[2:]).T
    x_min, y_min = obj_2d.min(axis=0)
    x_max, y_max = obj_2d.max(axis=0)

    obj_det = Detection(
        bbox=np.array([x_min - 5, y_min - 5, x_max + 5, y_max + 5]),
        mask=np.ones((480, 640), dtype=np.uint8),
        confidence=0.92,
        class_id=14,
        class_name="025_mug",
    )
    logger.info(f"  Object: {obj_det.class_name}, conf={obj_det.confidence:.2f}")

    vis_det = rgb.copy()
    bbox = obj_det.bbox.astype(int)
    cv2.rectangle(vis_det, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
    cv2.putText(vis_det, f"{obj_det.class_name} {obj_det.confidence:.2f}",
                (bbox[0], bbox[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(output_dir / "05_object_detection.png"), vis_det)
    logger.info("Saved: 05_object_detection.png")

    # Stage 4: Object 6D pose
    logger.info("\n--- Stage 4: Object 6D Pose Estimation ---")
    R_obj = scene["object_rotation"]
    t_obj = scene["object_translation"]

    obj_pose = PoseResult(
        rotation=R_obj,
        translation=t_obj,
        detection=obj_det,
        score=0.88,
        object_id="025_mug",
    )
    logger.info(f"  Translation: [{t_obj[0]:.3f}, {t_obj[1]:.3f}, {t_obj[2]:.3f}]")
    logger.info(f"  Euler angles: {obj_pose.euler_angles}")

    mesh_db = {14: obj_pts}
    vis_pose = visualizer.draw_poses(rgb, [obj_pose], K, mesh_db)
    cv2.imwrite(str(output_dir / "06_object_pose.png"), vis_pose)
    logger.info("Saved: 06_object_pose.png")

    # Stage 5: Depth processing
    logger.info("\n--- Stage 5: Depth Processing (CUDA) ---")
    cuda_ops = CUDAPointCloudOps()
    edges = cuda_ops.detect_depth_edges(depth.astype(np.float32))

    edges_vis = (edges * 255).astype(np.uint8)
    edges_colored = cv2.applyColorMap(edges_vis, cv2.COLORMAP_HOT)
    cv2.imwrite(str(output_dir / "07_depth_edges.png"), edges_colored)
    logger.info("Saved: 07_depth_edges.png")

    # Stage 6: Grasp analysis
    logger.info("\n--- Stage 6: Grasp Analysis ---")
    grasp_analyzer = GraspAnalyzer({"contact_threshold": 0.02})
    grasp_analyzer.load_model("cpu")

    grasp_results = []
    for hp in hand_poses:
        transformed_pts = (R_obj @ obj_pts.T).T + t_obj
        grasp = grasp_analyzer.analyze(hp.joints_3d, transformed_pts, t_obj)
        grasp_results.append(grasp)
        logger.info(f"  Grasp type: {grasp.grasp_type.value}")
        logger.info(f"  Confidence: {grasp.grasp_confidence:.2f}")
        logger.info(f"  Quality: {grasp.grasp_quality:.2f}")
        logger.info(f"  Contacts: {grasp.n_contacts}")
        logger.info(f"  Force closure: {grasp.force_closure}")
        logger.info(f"  Aperture: {grasp.aperture:.3f}m")

    if hand_poses and grasp_results:
        vis_grasp = visualizer.draw_hand_object_interaction(
            rgb, hand_poses[0], [obj_pose],
            grasp_results[0], K, mesh_db,
        )
        cv2.imwrite(str(output_dir / "08_grasp_analysis.png"), vis_grasp)
        logger.info("Saved: 08_grasp_analysis.png")

    # Stage 7: Tracking
    logger.info("\n--- Stage 7: Multi-Object Tracking ---")
    tracker = KalmanPoseTracker({"max_age": 10, "min_hits": 1})
    tracks = tracker.update([obj_pose])
    logger.info(f"  Active tracks: {len(tracks)}")
    for t in tracks:
        logger.info(f"    ID:{t.track_id} {t.class_name} pos=[{t.position[0]:.3f}, {t.position[1]:.3f}, {t.position[2]:.3f}]")

    vis_track = visualizer.draw_tracks(rgb, tracks, K)
    if hand_poses:
        vis_track = visualizer.draw_hand_skeleton(vis_track, hand_poses[0], K)
    cv2.imwrite(str(output_dir / "09_tracking.png"), vis_track)
    logger.info("Saved: 09_tracking.png")

    # Stage 8: Evaluation
    logger.info("\n--- Stage 8: Evaluation Metrics ---")

    hand_metrics = HandPoseMetrics({"pck_thresholds": [0.02, 0.05]})
    gt_joints = scene["hand_joints_3d"]
    if hand_poses:
        pred_joints = hand_poses[0].joints_3d
        hand_result = hand_metrics.evaluate_single(pred_joints, gt_joints)
        logger.info(f"  Hand MPJPE: {hand_result.mpjpe:.1f} mm")
        logger.info(f"  Hand PA-MPJPE: {hand_result.pa_mpjpe:.1f} mm")
        for th, val in hand_result.pck.items():
            logger.info(f"  PCK@{th:.3f}: {val:.1%}")

    obj_metrics = ObjectPoseMetrics()
    obj_result = obj_metrics.evaluate_single(
        obj_pts, R_obj, t_obj, scene["object_rotation"], scene["object_translation"], object_id=14
    )
    logger.info(f"  Object ADD: {obj_result.add:.4f}")
    logger.info(f"  Object ADD-S: {obj_result.add_s:.4f}")
    logger.info(f"  Rotation error: {obj_result.rotation_error:.2f} deg")
    logger.info(f"  Translation error: {obj_result.translation_error:.4f} m")

    # Comparison
    vis_final = vis_grasp if grasp_results else vis_pose
    vis_combined = visualizer.create_side_by_side(rgb, vis_final, depth)
    cv2.imwrite(str(output_dir / "10_comparison.png"), vis_combined)
    logger.info("Saved: 10_comparison.png")

    logger.info("\n" + "=" * 60)
    logger.info("DEMO COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Output directory: {output_dir.resolve()}")
    for f in sorted(output_dir.glob("*.png")):
        logger.info(f"  {f.name}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_demo()
