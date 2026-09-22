"""Download and prepare benchmark datasets (YCB-Video, LINEMOD, BOP)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATASETS = {
    "ycb_video": {
        "url": "https://rse-lab.cs.washington.edu/projects/posecnn/",
        "description": "YCB-Video: 133K frames, 21 objects, RGB-D with 6D pose GT",
        "size": "~256 GB (full) / ~2 GB (test subset)",
    },
    "linemod": {
        "url": "https://bop.felk.cvut.cz/datasets/",
        "description": "LINEMOD: 13 objects, ~1200 frames each, cluttered scenes",
        "size": "~2 GB",
    },
    "bop_ycbv": {
        "url": "https://bop.felk.cvut.cz/datasets/",
        "description": "BOP YCB-V: BOP-format version of YCB-Video",
        "size": "~4 GB (test)",
    },
}


class DownloadProgressBar(tqdm):
    def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with DownloadProgressBar(unit="B", unit_scale=True, desc=dest.name) as pbar:
        urlretrieve(url, str(dest), reporthook=pbar.update_to)


def setup_directory_structure(root: Path, dataset: str) -> None:
    """Create expected directory structure for a dataset."""
    dirs = {
        "ycb_video": ["data", "models", "image_sets"],
        "linemod": ["models"],
        "bop_ycbv": ["ycbv/models", "ycbv/test"],
    }

    for d in dirs.get(dataset, []):
        (root / d).mkdir(parents=True, exist_ok=True)
    logger.info("Directory structure created at %s", root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Pose Estimation Datasets")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), help="Dataset to download")
    parser.add_argument("--output", default="data/", help="Output root directory")
    parser.add_argument("--list", action="store_true", help="List available datasets")
    args = parser.parse_args()

    if args.list or not args.dataset:
        print("\nAvailable datasets:")
        for name, info in DATASETS.items():
            print(f"\n  {name}:")
            print(f"    {info['description']}")
            print(f"    Size: {info['size']}")
            print(f"    URL: {info['url']}")
        print(f"\nUsage: python -m scripts.download_datasets --dataset <name> --output data/")
        print("Note: Large datasets should be downloaded manually from their official sources.")
        return

    root = Path(args.output) / args.dataset
    setup_directory_structure(root, args.dataset)

    info = DATASETS[args.dataset]
    logger.info("Dataset: %s", args.dataset)
    logger.info("Description: %s", info["description"])
    logger.info("Size: %s", info["size"])
    logger.info("Download from: %s", info["url"])
    logger.info("Target directory: %s", root)
    logger.info(
        "\nPlease download the dataset manually from the URL above and "
        "extract it into the target directory. The directory structure "
        "has been created for you."
    )


if __name__ == "__main__":
    main()
