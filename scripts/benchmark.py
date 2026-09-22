"""Benchmark inference performance (FPS, latency, GPU memory)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.pipeline import PoseEstimationPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def benchmark_pipeline(
    pipeline: PoseEstimationPipeline,
    num_frames: int = 100,
    img_size: tuple[int, int] = (640, 480),
    warmup_frames: int = 10,
) -> dict:
    """Run inference on synthetic frames and measure performance."""
    results = {
        "img_size": list(img_size),
        "num_frames": num_frames,
        "warmup_frames": warmup_frames,
        "timings": [],
        "gpu_memory_mb": 0,
    }

    for i in range(warmup_frames):
        rgb = np.random.randint(0, 255, (img_size[1], img_size[0], 3), dtype=np.uint8)
        depth = np.random.randint(500, 1500, (img_size[1], img_size[0]), dtype=np.uint16)
        pipeline.process_frame(rgb, depth, visualize=False)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    all_timings: list[dict[str, float]] = []
    total_start = time.perf_counter()

    for i in range(num_frames):
        rgb = np.random.randint(0, 255, (img_size[1], img_size[0], 3), dtype=np.uint8)
        depth = np.random.randint(500, 1500, (img_size[1], img_size[0]), dtype=np.uint16)

        result = pipeline.process_frame(rgb, depth, visualize=False)
        all_timings.append(result.timings)

    total_time = time.perf_counter() - total_start

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        results["gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 1024 / 1024

    total_ms = [t["total_ms"] for t in all_timings]
    fps_values = [t.get("fps", 0) for t in all_timings]

    results["total_time_s"] = total_time
    results["avg_fps"] = num_frames / total_time
    results["avg_latency_ms"] = float(np.mean(total_ms))
    results["p50_latency_ms"] = float(np.percentile(total_ms, 50))
    results["p95_latency_ms"] = float(np.percentile(total_ms, 95))
    results["p99_latency_ms"] = float(np.percentile(total_ms, 99))
    results["min_latency_ms"] = float(np.min(total_ms))
    results["max_latency_ms"] = float(np.max(total_ms))

    stage_keys = ["detection_ms", "pose_ms", "icp_ms", "tracking_ms"]
    for key in stage_keys:
        values = [t.get(key, 0) for t in all_timings]
        if any(v > 0 for v in values):
            results[f"avg_{key}"] = float(np.mean(values))
            results[f"p95_{key}"] = float(np.percentile(values, 95))

    if torch.cuda.is_available():
        results["gpu_name"] = torch.cuda.get_device_name(0)
        results["cuda_version"] = torch.version.cuda

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 6D Pose Estimation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--img-width", type=int, default=640)
    parser.add_argument("--img-height", type=int, default=480)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", default="results/benchmark.json")
    parser.add_argument("--detector-weights", default="")
    parser.add_argument("--pose-weights", default="")
    args = parser.parse_args()

    pipeline = PoseEstimationPipeline(config_path=args.config)
    pipeline.setup(
        detector_weights=args.detector_weights,
        pose_weights=args.pose_weights,
    )

    logger.info("Running benchmark: %d frames at %dx%d", args.num_frames, args.img_width, args.img_height)

    results = benchmark_pipeline(
        pipeline,
        num_frames=args.num_frames,
        img_size=(args.img_width, args.img_height),
        warmup_frames=args.warmup,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("=== Benchmark Results ===")
    logger.info("  Average FPS: %.1f", results["avg_fps"])
    logger.info("  Avg latency: %.1f ms", results["avg_latency_ms"])
    logger.info("  P95 latency: %.1f ms", results["p95_latency_ms"])
    logger.info("  P99 latency: %.1f ms", results["p99_latency_ms"])
    logger.info("  GPU memory:  %.0f MB", results.get("gpu_memory_mb", 0))
    if "gpu_name" in results:
        logger.info("  GPU: %s (CUDA %s)", results["gpu_name"], results["cuda_version"])
    logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
