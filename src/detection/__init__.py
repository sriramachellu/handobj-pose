from .detector import Detector, Detection
from .yolov8_detector import YOLOv8Detector
from .mask_rcnn_detector import MaskRCNNDetector
from .hand_detector import HandDetector, HandDetection

__all__ = [
    "Detector", "Detection", "YOLOv8Detector", "MaskRCNNDetector",
    "HandDetector", "HandDetection",
]
