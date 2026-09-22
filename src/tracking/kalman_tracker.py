"""Kalman filter-based 6D pose tracker.

Tracks detected objects across video frames by maintaining a state
estimate (position + velocity in SE(3)) for each tracked object,
using Hungarian algorithm for data association.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from src.pose.pose_estimator import PoseResult

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """State of a tracked object across frames."""

    track_id: int
    class_name: str
    state: np.ndarray  # [x, y, z, vx, vy, vz, qw, qx, qy, qz]
    covariance: np.ndarray  # 10x10
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    history: list[PoseResult] = field(default_factory=list)

    @property
    def position(self) -> np.ndarray:
        return self.state[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.state[3:6]

    @property
    def quaternion(self) -> np.ndarray:
        return self.state[6:10]

    @property
    def rotation_matrix(self) -> np.ndarray:
        q = self.quaternion
        return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

    min_hits: int = 3

    @property
    def is_confirmed(self) -> bool:
        return self.hits >= self.min_hits

    @property
    def transform_4x4(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.rotation_matrix
        T[:3, 3] = self.position
        return T


class KalmanPoseTracker:
    """Multi-object 6D pose tracker using Extended Kalman Filter.

    Maintains track identities across frames via:
        1. Kalman prediction step (constant-velocity model)
        2. Hungarian assignment between predictions and new detections
        3. Kalman update for matched tracks
        4. Track birth/death management
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.process_noise = self.config.get("process_noise", 0.01)
        self.measurement_noise = self.config.get("measurement_noise", 0.1)
        self.max_age = self.config.get("max_age", 10)
        self.min_hits = self.config.get("min_hits", 3)
        self.iou_threshold = self.config.get("iou_threshold", 0.3)
        self.distance_threshold = 0.15  # meters

        self.tracks: list[TrackedObject] = []
        self._next_id = 0

    def update(self, pose_results: list[PoseResult]) -> list[TrackedObject]:
        """Update tracker with new frame's pose estimates.

        Returns list of confirmed tracks.
        """
        for track in self.tracks:
            self._predict(track)

        if len(self.tracks) > 0 and len(pose_results) > 0:
            matched, unmatched_tracks, unmatched_dets = self._associate(pose_results)

            for track_idx, det_idx in matched:
                self._update_track(self.tracks[track_idx], pose_results[det_idx])

            for det_idx in unmatched_dets:
                self._init_track(pose_results[det_idx])

            for track_idx in unmatched_tracks:
                self.tracks[track_idx].time_since_update += 1
        elif len(pose_results) > 0:
            for pr in pose_results:
                self._init_track(pr)
        elif len(self.tracks) > 0:
            for track in self.tracks:
                track.time_since_update += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return [t for t in self.tracks if t.is_confirmed]

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 0

    def _predict(self, track: TrackedObject) -> None:
        """Kalman predict step with constant-velocity motion model."""
        dt = 1.0  # assume constant frame rate

        # State transition: position += velocity * dt
        F = np.eye(10)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        track.state = F @ track.state

        # Normalize quaternion
        q = track.state[6:10]
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-8:
            track.state[6:10] = q / q_norm

        Q = np.eye(10) * self.process_noise
        Q[6:10, 6:10] *= 0.1  # lower noise for rotation
        track.covariance = F @ track.covariance @ F.T + Q
        track.age += 1

    def _update_track(self, track: TrackedObject, pose: PoseResult) -> None:
        """Kalman update step with measurement."""
        z = self._pose_to_measurement(pose)

        H = np.eye(10)[:7, :]  # observe position (3) + quaternion (4), not velocity
        R = np.eye(7) * self.measurement_noise

        y = z - H @ track.state  # innovation

        # Handle quaternion sign ambiguity
        if y[3:7] @ track.state[6:10] < 0:
            z[3:7] *= -1
            y = z - H @ track.state

        S = H @ track.covariance @ H.T + R
        K = track.covariance @ H.T @ np.linalg.inv(S)

        track.state = track.state + K @ y
        q = track.state[6:10]
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-8:
            track.state[6:10] = q / q_norm

        I_KH = np.eye(10) - K @ H
        track.covariance = I_KH @ track.covariance

        track.hits += 1
        track.time_since_update = 0
        track.history.append(pose)

    def _init_track(self, pose: PoseResult) -> None:
        """Create a new track from an unmatched detection."""
        state = np.zeros(10)
        state[:3] = pose.translation.flatten()
        q = Rotation.from_matrix(pose.rotation).as_quat()  # [x, y, z, w]
        state[6:10] = [q[3], q[0], q[1], q[2]]  # [w, x, y, z]

        covariance = np.eye(10) * 0.1
        covariance[3:6, 3:6] *= 10  # high uncertainty on initial velocity

        track = TrackedObject(
            track_id=self._next_id,
            class_name=pose.detection.class_name,
            state=state,
            covariance=covariance,
            hits=1,
            history=[pose],
            min_hits=self.min_hits,
        )
        self.tracks.append(track)
        self._next_id += 1

    def _associate(
        self, detections: list[PoseResult]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Associate detections to tracks using Hungarian algorithm."""
        n_tracks = len(self.tracks)
        n_dets = len(detections)

        cost = np.zeros((n_tracks, n_dets))
        for i, track in enumerate(self.tracks):
            for j, det in enumerate(detections):
                t_pos = track.position
                d_pos = det.translation.flatten()
                pos_dist = np.linalg.norm(t_pos - d_pos)

                t_rot = track.rotation_matrix
                d_rot = det.rotation
                rot_diff = t_rot.T @ d_rot
                rot_angle = np.arccos(np.clip((np.trace(rot_diff) - 1) / 2, -1, 1))

                cost[i, j] = pos_dist + 0.1 * rot_angle

                # class mismatch penalty
                if track.class_name != det.detection.class_name:
                    cost[i, j] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost)

        matched = []
        unmatched_tracks = list(range(n_tracks))
        unmatched_dets = list(range(n_dets))

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < self.distance_threshold:
                matched.append((r, c))
                unmatched_tracks.remove(r)
                unmatched_dets.remove(c)

        return matched, unmatched_tracks, unmatched_dets

    @staticmethod
    def _pose_to_measurement(pose: PoseResult) -> np.ndarray:
        """Convert PoseResult to 7D measurement vector [x, y, z, qw, qx, qy, qz]."""
        z = np.zeros(7)
        z[:3] = pose.translation.flatten()
        q = Rotation.from_matrix(pose.rotation).as_quat()  # [x, y, z, w]
        z[3:7] = [q[3], q[0], q[1], q[2]]  # [w, x, y, z]
        return z
