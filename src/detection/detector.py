"""Base detector interface and detection data structure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """Single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: np.ndarray  # [x1, y1, x2, y2]
    mask: np.ndarray | None = None  # H x W binary mask
    depth_roi: np.ndarray | None = None  # cropped depth within bbox
    metadata: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )

    @property
    def area(self) -> float:
        return max(0, self.bbox[2] - self.bbox[0]) * max(0, self.bbox[3] - self.bbox[1])


class Detector(ABC):
    """Abstract base class for object detectors."""

    @abstractmethod
    def load_model(self, model_path: str, device: str = "cuda:0") -> None:
        ...

    @abstractmethod
    def detect(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> list[Detection]:
        ...

    @abstractmethod
    def warmup(self, img_size: tuple[int, int] = (640, 480)) -> None:
        """Run a dummy forward pass to warm up the model."""
        ...
