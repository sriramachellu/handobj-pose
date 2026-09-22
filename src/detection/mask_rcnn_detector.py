"""Mask R-CNN instance segmentation detector using torchvision."""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.transforms import functional as F

from .detector import Detection, Detector

logger = logging.getLogger(__name__)


class MaskRCNNDetector(Detector):
    """Mask R-CNN detector using torchvision pretrained models.

    Provides an alternative to YOLOv8 with typically higher mask quality
    at the cost of slower inference speed.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.model: torch.nn.Module | None = None
        self.device = "cuda:0"
        self.confidence = self.config.get("confidence", 0.5)
        self.nms_threshold = self.config.get("nms_threshold", 0.3)
        self.min_size = self.config.get("min_size", 800)
        self.max_size = self.config.get("max_size", 1333)
        self.weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.class_names = self.weights.meta["categories"]

    def load_model(self, model_path: str = "", device: str = "cuda:0") -> None:
        self.device = device

        if model_path and model_path != "pretrained":
            self.model = maskrcnn_resnet50_fpn_v2(weights=None)
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            self.model.load_state_dict(state_dict)
        else:
            self.model = maskrcnn_resnet50_fpn_v2(weights=self.weights)

        self.model.to(device)
        self.model.eval()
        logger.info("Mask R-CNN loaded on %s", device)

    def warmup(self, img_size: tuple[int, int] = (640, 480)) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        dummy = torch.zeros(1, 3, img_size[1], img_size[0], device=self.device)
        with torch.no_grad():
            self.model(dummy)
        logger.info("Mask R-CNN warmup complete")

    @torch.no_grad()
    def detect(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> list[Detection]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        img_tensor = F.to_tensor(rgb).to(self.device)
        outputs = self.model([img_tensor])[0]

        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy()
        masks = outputs["masks"].cpu().numpy()

        keep = scores >= self.confidence
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
        masks = masks[keep]

        keep_nms = torchvision.ops.nms(
            torch.from_numpy(boxes),
            torch.from_numpy(scores),
            self.nms_threshold,
        ).numpy()

        detections: list[Detection] = []
        for i in keep_nms:
            bbox = boxes[i].astype(np.float32)
            mask = (masks[i, 0] > 0.5).astype(np.uint8)

            if mask.shape[:2] != rgb.shape[:2]:
                mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)

            cls_id = int(labels[i])
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

            depth_roi = None
            if depth is not None:
                x1, y1, x2, y2 = bbox.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(depth.shape[1], x2), min(depth.shape[0], y2)
                depth_roi = depth[y1:y2, x1:x2].copy()

            detections.append(Detection(
                class_id=cls_id,
                class_name=cls_name,
                confidence=float(scores[i]),
                bbox=bbox,
                mask=mask,
                depth_roi=depth_roi,
            ))

        logger.debug("Mask R-CNN detected %d objects", len(detections))
        return detections
