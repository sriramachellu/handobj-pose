"""Visualization for hand-object 6D pose estimation.

Renders hand skeletons (21 joints + bones), object 6D poses,
grasp contact points, and interaction overlays on RGB images.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.detection.hand_detector import HAND_BONES, FINGERTIP_IDS, HandDetection
from src.pose.grasp_analyzer import GraspResult, GraspType
from src.pose.hand_pose import HandPose3D
from src.pose.pose_estimator import PoseResult
from src.tracking.kalman_tracker import TrackedObject


class PoseVisualizer:
    """Renders hand-object pose overlays on RGB images."""

    COLORS = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        (128, 0, 255), (0, 128, 255), (255, 0, 128), (0, 255, 128),
    ]

    FINGER_COLORS = [
        (255, 128, 0),   # thumb - orange
        (0, 255, 128),   # index - green
        (0, 128, 255),   # middle - blue
        (255, 0, 128),   # ring - pink
        (128, 0, 255),   # pinky - purple
    ]

    GRASP_COLORS = {
        GraspType.POWER: (0, 0, 255),
        GraspType.PRECISION: (0, 255, 0),
        GraspType.PINCH: (255, 255, 0),
        GraspType.LATERAL: (255, 128, 0),
        GraspType.TRIPOD: (128, 0, 255),
        GraspType.NO_GRASP: (128, 128, 128),
    }

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        hand_cfg = self.config.get("hand_skeleton", {})
        self.joint_radius = hand_cfg.get("joint_radius", 4)
        self.bone_thickness = hand_cfg.get("bone_thickness", 2)
        self.joint_color = tuple(hand_cfg.get("joint_color", [0, 255, 255]))
        self.bone_color = tuple(hand_cfg.get("bone_color", [255, 255, 0]))
        self.fingertip_color = tuple(hand_cfg.get("fingertip_color", [0, 255, 0]))

        obj_cfg = self.config.get("object_pose", {})
        self.axes_length = obj_cfg.get("axes_length", 0.1)
        self.axes_thickness = obj_cfg.get("axes_thickness", 2)

        grasp_cfg = self.config.get("grasp", {})
        self.contact_color = tuple(grasp_cfg.get("contact_color", [255, 0, 128]))
        self.contact_radius = grasp_cfg.get("contact_radius", 6)

        self.show_labels = self.config.get("show_labels", True)
        self.show_confidence = self.config.get("show_confidence", True)

    # ── Hand skeleton ──

    def draw_hand_skeleton(
        self,
        image: np.ndarray,
        hand: HandDetection | HandPose3D,
        camera_k: np.ndarray | None = None,
    ) -> np.ndarray:
        vis = image.copy()

        if isinstance(hand, HandPose3D) and camera_k is not None:
            kpts = self._project_hand_3d(hand.joints_3d, camera_k)
        elif isinstance(hand, HandPose3D):
            kpts = hand.joints_2d
        else:
            kpts = hand.keypoints_2d

        if kpts is None:
            return vis

        for parent, child in HAND_BONES:
            p1 = tuple(kpts[parent].astype(int))
            p2 = tuple(kpts[child].astype(int))
            finger_idx = (child - 1) // 4 if child > 0 else 0
            color = self.FINGER_COLORS[min(finger_idx, 4)]
            cv2.line(vis, p1, p2, color, self.bone_thickness, cv2.LINE_AA)

        for i in range(21):
            pt = tuple(kpts[i].astype(int))
            if i in FINGERTIP_IDS:
                cv2.circle(vis, pt, self.joint_radius + 2, self.fingertip_color, -1, cv2.LINE_AA)
            elif i == 0:
                cv2.circle(vis, pt, self.joint_radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(vis, pt, self.joint_radius, self.joint_color, -1, cv2.LINE_AA)

        return vis

    def draw_hand_bbox(
        self,
        image: np.ndarray,
        hand: HandDetection,
    ) -> np.ndarray:
        vis = image.copy()
        bbox = hand.bbox.astype(int)
        color = (0, 255, 255) if hand.handedness == "Right" else (255, 0, 255)
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)

        label = f"{hand.handedness} {hand.confidence:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (bbox[0], bbox[1] - h - 6), (bbox[0] + w + 4, bbox[1]), color, -1)
        cv2.putText(vis, label, (bbox[0] + 2, bbox[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return vis

    # ── Object pose ──

    def draw_poses(
        self,
        image: np.ndarray,
        poses: list[PoseResult],
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        vis = image.copy()
        for i, pose in enumerate(poses):
            color = self.COLORS[i % len(self.COLORS)]
            self.draw_axes(vis, pose.rotation, pose.translation, camera_k, color)
            if mesh_db and pose.detection.class_id in mesh_db:
                points = mesh_db[pose.detection.class_id]
                self.draw_3d_bbox(vis, pose.rotation, pose.translation, points, camera_k, color)
            if self.show_labels:
                label = pose.object_id or pose.detection.class_name
                if self.show_confidence:
                    label += f" {pose.score:.2f}"
                self.draw_label(vis, label, pose.detection.bbox, color)
        return vis

    def draw_axes(
        self,
        image: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        camera_k: np.ndarray,
        color: tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        origin = t.flatten()
        axes = np.float32([
            [self.axes_length, 0, 0],
            [0, self.axes_length, 0],
            [0, 0, self.axes_length],
        ])
        axes_world = (R @ axes.T).T + origin
        all_points = np.vstack([origin, axes_world])
        projected = self._project_points(all_points, camera_k)
        if projected is None:
            return image
        o = tuple(projected[0].astype(int))
        cv2.line(image, o, tuple(projected[1].astype(int)), (0, 0, 255), self.axes_thickness)
        cv2.line(image, o, tuple(projected[2].astype(int)), (0, 255, 0), self.axes_thickness)
        cv2.line(image, o, tuple(projected[3].astype(int)), (255, 0, 0), self.axes_thickness)
        return image

    def draw_3d_bbox(
        self,
        image: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        model_points: np.ndarray,
        camera_k: np.ndarray,
        color: tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        mn = model_points.min(axis=0)
        mx = model_points.max(axis=0)
        corners = np.array([
            [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]],
            [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
            [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]],
            [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
        ])
        corners_world = (R @ corners.T).T + t.flatten()
        projected = self._project_points(corners_world, camera_k)
        if projected is None:
            return image
        pts = projected.astype(int)
        for i, j in [(0,1),(1,2),(2,3),(3,0)]:
            cv2.line(image, tuple(pts[i]), tuple(pts[j]), color, 2)
        for i, j in [(4,5),(5,6),(6,7),(7,4)]:
            cv2.line(image, tuple(pts[i]), tuple(pts[j]), color, 2)
        for i, j in [(0,4),(1,5),(2,6),(3,7)]:
            cv2.line(image, tuple(pts[i]), tuple(pts[j]), color, 1)
        return image

    # ── Grasp visualization ──

    def draw_grasp(
        self,
        image: np.ndarray,
        grasp: GraspResult,
        hand: HandPose3D,
        camera_k: np.ndarray,
    ) -> np.ndarray:
        vis = image.copy()

        for cp in grasp.contact_points:
            if cp.is_contact:
                pt_2d = self._project_points(cp.position_3d.reshape(1, 3), camera_k)
                if pt_2d is not None:
                    center = tuple(pt_2d[0].astype(int))
                    cv2.circle(vis, center, self.contact_radius, self.contact_color, -1, cv2.LINE_AA)
                    cv2.circle(vis, center, self.contact_radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

        color = self.GRASP_COLORS.get(grasp.grasp_type, (128, 128, 128))
        label = f"{grasp.grasp_type.value} ({grasp.grasp_confidence:.0%})"
        quality_label = f"Q:{grasp.grasp_quality:.2f} C:{grasp.n_contacts}"

        h, w = vis.shape[:2]
        cv2.rectangle(vis, (10, h - 60), (250, h - 10), (0, 0, 0), -1)
        cv2.rectangle(vis, (10, h - 60), (250, h - 10), color, 2)
        cv2.putText(vis, label, (15, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(vis, quality_label, (15, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        if grasp.force_closure:
            cv2.putText(vis, "FC", (220, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        return vis

    # ── Tracking ──

    def draw_tracks(
        self,
        image: np.ndarray,
        tracks: list[TrackedObject],
        camera_k: np.ndarray,
    ) -> np.ndarray:
        vis = image.copy()
        for track in tracks:
            color = self.COLORS[track.track_id % len(self.COLORS)]
            self.draw_axes(vis, track.rotation_matrix, track.position, camera_k, color)
            origin_px = self._project_points(track.position.reshape(1, 3), camera_k)
            if origin_px is not None:
                pt = tuple(origin_px[0].astype(int))
                label = f"ID:{track.track_id} {track.class_name}"
                cv2.putText(vis, label, (pt[0] + 10, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                vel = track.velocity
                if np.linalg.norm(vel) > 0.001:
                    end_pos = track.position + vel * 5
                    end_px = self._project_points(end_pos.reshape(1, 3), camera_k)
                    if end_px is not None:
                        cv2.arrowedLine(vis, pt, tuple(end_px[0].astype(int)),
                                        color, 2, tipLength=0.3)
        return vis

    # ── Combined hand-object view ──

    def draw_hand_object_interaction(
        self,
        image: np.ndarray,
        hand_pose: HandPose3D,
        object_poses: list[PoseResult],
        grasp: GraspResult | None,
        camera_k: np.ndarray,
        mesh_db: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        vis = self.draw_poses(image, object_poses, camera_k, mesh_db)
        vis = self.draw_hand_skeleton(vis, hand_pose, camera_k)
        if grasp is not None:
            vis = self.draw_grasp(vis, grasp, hand_pose, camera_k)
        return vis

    # ── Utility ──

    def draw_label(
        self,
        image: np.ndarray,
        label: str,
        bbox: np.ndarray,
        color: tuple[int, int, int],
    ) -> np.ndarray:
        x1, y1 = int(bbox[0]), int(bbox[1])
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - h - 6), (x1 + w + 4, y1), color, -1)
        cv2.putText(image, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return image

    @staticmethod
    def _project_points(points: np.ndarray, camera_k: np.ndarray) -> np.ndarray | None:
        if points.ndim == 1:
            points = points.reshape(1, 3)
        proj = camera_k @ points.T
        z = proj[2]
        if np.any(z <= 0):
            return None
        return np.stack([proj[0] / z, proj[1] / z], axis=-1)

    @staticmethod
    def _project_hand_3d(joints_3d: np.ndarray, camera_k: np.ndarray) -> np.ndarray | None:
        valid = joints_3d[:, 2] > 0
        if not np.any(valid):
            return None
        proj = camera_k @ joints_3d.T
        z = proj[2]
        z[z <= 0] = 1e-6
        kpts_2d = np.stack([proj[0] / z, proj[1] / z], axis=-1)
        return kpts_2d

    @staticmethod
    def create_side_by_side(
        image: np.ndarray,
        vis_image: np.ndarray,
        depth: np.ndarray | None = None,
    ) -> np.ndarray:
        panels = [image, vis_image]
        if depth is not None:
            depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
            depth_vis = cv2.applyColorMap(depth_vis.astype(np.uint8), cv2.COLORMAP_JET)
            panels.append(depth_vis)
        max_h = max(p.shape[0] for p in panels)
        resized = []
        for p in panels:
            if p.shape[0] != max_h:
                scale = max_h / p.shape[0]
                p = cv2.resize(p, (int(p.shape[1] * scale), max_h))
            resized.append(p)
        return np.hstack(resized)
