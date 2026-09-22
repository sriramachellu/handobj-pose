"""Run 6D pose estimation inference on RGB-D images or video sequences."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.pipeline import PoseEstimationPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def run_on_image(pipeline: PoseEstimationPipeline, rgb_path: str, depth_path: str, output_path: str) -> None:
    rgb = cv2.imread(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    result = pipeline.process_frame(rgb, depth, visualize=True)

    logger.info(
        "Detected %d objects, %d poses | %s",
        len(result.detections),
        len(result.refined_poses),
        " | ".join(f"{k}: {v:.1f}" for k, v in result.timings.items()),
    )

    if result.visualization is not None:
        vis_bgr = cv2.cvtColor(result.visualization, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, vis_bgr)
        logger.info("Saved visualization to %s", output_path)

    for i, pose in enumerate(result.refined_poses):
        logger.info(
            "  Object %d: %s | pos=[%.3f, %.3f, %.3f] | score=%.3f",
            i, pose.object_id,
            *pose.translation.flatten()[:3],
            pose.score,
        )


def run_on_sequence(pipeline: PoseEstimationPipeline, seq_dir: str, output_dir: str) -> None:
    seq_path = Path(seq_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rgb_files = sorted(seq_path.glob("rgb/*.png")) or sorted(seq_path.glob("color/*.png"))
    if not rgb_files:
        logger.error("No RGB images found in %s", seq_dir)
        return

    for rgb_file in rgb_files:
        depth_file = seq_path / "depth" / rgb_file.name
        if not depth_file.exists():
            depth_file = seq_path / "depth" / rgb_file.name.replace("color", "depth")

        rgb = cv2.imread(str(rgb_file))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED) if depth_file.exists() else np.zeros(rgb.shape[:2], dtype=np.uint16)

        result = pipeline.process_frame(rgb, depth, visualize=True)

        if result.visualization is not None:
            vis_bgr = cv2.cvtColor(result.visualization, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path / rgb_file.name), vis_bgr)

        logger.info(
            "%s: %d objects | %.1f FPS",
            rgb_file.name, len(result.refined_poses), result.timings.get("fps", 0),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="6D Object Pose Estimation Inference")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    parser.add_argument("--rgb", help="Input RGB image path")
    parser.add_argument("--depth", help="Input depth image path")
    parser.add_argument("--sequence", help="Input sequence directory")
    parser.add_argument("--output", default="outputs/", help="Output directory")
    parser.add_argument("--detector-weights", default="", help="Detector model weights")
    parser.add_argument("--pose-weights", default="", help="Pose estimator weights")
    parser.add_argument("--device", default="cuda:0", help="Compute device")
    args = parser.parse_args()

    pipeline = PoseEstimationPipeline(config_path=args.config)
    pipeline.setup(
        detector_weights=args.detector_weights,
        pose_weights=args.pose_weights,
    )

    Path(args.output).mkdir(parents=True, exist_ok=True)

    if args.rgb and args.depth:
        output_path = str(Path(args.output) / "result.png")
        run_on_image(pipeline, args.rgb, args.depth, output_path)
    elif args.sequence:
        run_on_sequence(pipeline, args.sequence, args.output)
    else:
        logger.error("Provide --rgb/--depth for single image or --sequence for video")
        sys.exit(1)


if __name__ == "__main__":
    main()
