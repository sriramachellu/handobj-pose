"""Evaluate 6D pose estimation on benchmark datasets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.data.bop import BOPDataset
from src.data.linemod import LINEMODDataset
from src.data.ycb_video import YCBVideoDataset
from src.evaluation.metrics import PoseMetrics
from src.pipeline import PoseEstimationPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATASETS = {
    "ycb_video": YCBVideoDataset,
    "linemod": LINEMODDataset,
    "bop": BOPDataset,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 6D Pose Estimation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--data-root", required=True, help="Dataset root directory")
    parser.add_argument("--output", default="results/", help="Results output directory")
    parser.add_argument("--detector-weights", default="")
    parser.add_argument("--pose-weights", default="")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit evaluation samples (0=all)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    dataset_cls = DATASETS[args.dataset]
    if args.dataset == "bop":
        bop_cfg = config.get("data", {}).get("bop", {})
        dataset = dataset_cls(
            root=args.data_root,
            dataset=bop_cfg.get("dataset", "ycbv"),
            split=bop_cfg.get("split", "test"),
        )
    else:
        ds_cfg = config.get("data", {}).get(args.dataset, {})
        dataset = dataset_cls(root=args.data_root, split=ds_cfg.get("split", "test"))

    pipeline = PoseEstimationPipeline(config=config)

    mesh_db = {}
    for obj_id in dataset.get_object_names():
        mesh = dataset.get_object_mesh(obj_id)
        if len(mesh) > 0:
            mesh_db[obj_id] = mesh

    sample_0 = dataset[0]
    pipeline.setup(
        detector_weights=args.detector_weights,
        pose_weights=args.pose_weights,
        camera_k=sample_0.camera_k,
        mesh_db=mesh_db,
    )

    metrics = PoseMetrics(config.get("evaluation", {}))
    all_results = []

    n_samples = len(dataset)
    if args.max_samples > 0:
        n_samples = min(n_samples, args.max_samples)

    logger.info("Evaluating on %d samples from %s", n_samples, args.dataset)

    for idx in tqdm(range(n_samples), desc="Evaluating"):
        sample = dataset[idx]
        pipeline_result = pipeline.process_frame(sample.rgb, sample.depth, visualize=False)

        for i, pose in enumerate(pipeline_result.refined_poses):
            matched_gt_idx = _match_detection_to_gt(
                pose, sample.object_ids, sample.gt_translations
            )
            if matched_gt_idx < 0:
                continue

            obj_id = sample.object_ids[matched_gt_idx]
            model_pts = mesh_db.get(obj_id)
            if model_pts is None:
                continue

            diameter = PoseMetrics.compute_model_diameter(model_pts)

            eval_result = metrics.evaluate_single(
                model_points=model_pts,
                R_pred=pose.rotation,
                t_pred=pose.translation,
                R_gt=sample.gt_rotations[matched_gt_idx],
                t_gt=sample.gt_translations[matched_gt_idx],
                object_id=obj_id,
                diameter=diameter,
            )
            all_results.append(eval_result)

    summary = metrics.evaluate_batch(all_results)
    per_object = metrics.per_object_metrics(all_results)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_data = {
        "dataset": args.dataset,
        "num_samples": n_samples,
        "summary": summary,
        "per_object": {str(k): v for k, v in per_object.items()},
    }

    with open(output_dir / f"{args.dataset}_results.json", "w") as f:
        json.dump(results_data, f, indent=2)

    logger.info("=== Evaluation Results (%s) ===", args.dataset)
    for key, val in summary.items():
        logger.info("  %s: %.4f", key, val)

    obj_names = dataset.get_object_names()
    for obj_id, obj_metrics in per_object.items():
        name = obj_names.get(obj_id, f"obj_{obj_id}")
        logger.info(
            "  %s: ADD-S=%.4f, Prec=%.2f%%",
            name, obj_metrics["add_s_mean"], obj_metrics["precision_add_s"] * 100,
        )


def _match_detection_to_gt(
    pose, gt_object_ids: list[int], gt_translations: list[np.ndarray]
) -> int:
    """Match a predicted pose to the nearest ground-truth object."""
    best_idx = -1
    best_dist = float("inf")

    for i, (gt_id, gt_t) in enumerate(zip(gt_object_ids, gt_translations)):
        dist = np.linalg.norm(pose.translation.flatten() - np.array(gt_t).flatten())
        if dist < best_dist and dist < 0.2:
            best_dist = dist
            best_idx = i

    return best_idx


if __name__ == "__main__":
    main()
