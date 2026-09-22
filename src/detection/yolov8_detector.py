"""YOLOv8 instance segmentation detector."""

from __future__ import annotations

import logging

import numpy as np
import torch
from ultralytics import YOLO

from .detector import Detection, Detector

logger = logging.getLogger(__name__)


class YOLOv8Detector(Detector):
    """Object detection and instance segmentation using YOLOv8.

    Uses Ultralytics YOLOv8-seg models for simultaneous bounding box
    detection and instance mask prediction on RGB warehouse bin images.
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.model: YOLO | None = None
        self.device = "cuda:0"
        self.confidence = self.config.get("confidence", 0.5)
        self.iou_threshold = self.config.get("iou_threshold", 0.45)
        self.img_size = self.config.get("img_size", 640)
        self.max_detections = self.config.get("max_detections", 50)

    def load_model(self, model_path: str = "yolov8x-seg.pt", device: str = "cuda:0") -> None:
        self.device = device
        self.model = YOLO(model_path)
        self.model.to(device)
        logger.info("YOLOv8 model loaded from %s on %s", model_path, device)

    def warmup(self, img_size: tuple[int, int] = (640, 480)) -> None:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        dummy = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        self.model.predict(dummy, verbose=False)
        logger.info("YOLOv8 warmup complete")

    def detect(self, rgb: np.ndarray, depth: np.ndarray | None = None) -> list[Detection]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        results = self.model.predict(
            rgb,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            max_det=self.max_detections,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results or len(results) == 0:
            return detections

        result = results[0]
        boxes = result.boxes
        masks = result.masks

        for i in range(len(boxes)):
            bbox = boxes.xyxy[i].cpu().numpy().astype(np.float32)
            conf = float(boxes.conf[i].cpu())
            cls_id = int(boxes.cls[i].cpu())
            cls_name = result.names.get(cls_id, f"class_{cls_id}")

            mask = None
            if masks is not None:
                mask = masks.data[i].cpu().numpy().astype(np.uint8)
                if mask.shape[:2] != rgb.shape[:2]:
                    import cv2
                    mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)

            depth_roi = None
            if depth is not None:
                x1, y1, x2, y2 = bbox.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(depth.shape[1], x2), min(depth.shape[0], y2)
                depth_roi = depth[y1:y2, x1:x2].copy()

            detections.append(Detection(
                class_id=cls_id,
                class_name=cls_name,
                confidence=conf,
                bbox=bbox,
                mask=mask,
                depth_roi=depth_roi,
            ))

        logger.debug("YOLOv8 detected %d objects", len(detections))
        return detections

    def detect_batch(
        self, images: list[np.ndarray], depth_maps: list[np.ndarray | None] | None = None
    ) -> list[list[Detection]]:
        """Run detection on a batch of images for higher throughput."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        results = self.model.predict(
            images,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            max_det=self.max_detections,
            verbose=False,
            stream=True,
        )

        all_detections: list[list[Detection]] = []
        for idx, result in enumerate(results):
            depth = depth_maps[idx] if depth_maps else None
            frame_dets: list[Detection] = []

            for i in range(len(result.boxes)):
                bbox = result.boxes.xyxy[i].cpu().numpy().astype(np.float32)
                conf = float(result.boxes.conf[i].cpu())
                cls_id = int(result.boxes.cls[i].cpu())
                cls_name = result.names.get(cls_id, f"class_{cls_id}")

                mask = None
                if result.masks is not None:
                    mask = result.masks.data[i].cpu().numpy().astype(np.uint8)

                depth_roi = None
                if depth is not None:
                    x1, y1, x2, y2 = bbox.astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(depth.shape[1], x2), min(depth.shape[0], y2)
                    depth_roi = depth[y1:y2, x1:x2].copy()

                frame_dets.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=bbox,
                    mask=mask,
                    depth_roi=depth_roi,
                ))

            all_detections.append(frame_dets)

        return all_detections

    def export_onnx(self, output_path: str, img_size: int = 640) -> str:
        """Export model to ONNX format for TensorRT deployment."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self.model.export(format="onnx", imgsz=img_size, dynamic=True)
