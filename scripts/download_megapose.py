#!/usr/bin/env python3
"""
Download MegaPose datasets from HuggingFace.

This script downloads MegaPose-GSO and MegaPose-ShapeNetCore datasets from the 
BOP benchmark HuggingFace repository in the format expected by MegaPose dataloaders.

Reference: https://github.com/thodan/bop_toolkit/blob/master/docs/bop_challenge_2023_training_datasets.md
"""

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin

try:
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm
except ImportError:
    print("Error: Required packages not installed.")
    print("Please install: pip install huggingface_hub tqdm")
    sys.exit(1)


# Dataset configuration
REPO_ID = "bop-benchmark/megapose"
DATASETS = {
    "gso": {
        "name": "MegaPose-GSO",
        "num_shards": 1040,
        "metadata_files": ["gso_models.json", "key_to_shard.json"],
    },
    "shapenet": {
        "name": "MegaPose-ShapeNetCore",
        "num_shards": 1040,
        "metadata_files": ["shapenet_models.json", "key_to_shard.json"],
    },
}


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def download_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    repo_type: str = "dataset",
    resume: bool = True,
) -> Optional[str]:
    """
    Download a single file from HuggingFace Hub.
    
    Args:
        repo_id: HuggingFace repository ID
        filename: Path to file within the repository
        local_dir: Local directory to save the file
        repo_type: Type of repository (default: "dataset")
        resume: Whether to resume partial downloads
        
    Returns:
        Path to downloaded file, or None if download failed
    """
    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=resume,
        )
        return downloaded_path
    except Exception as e:
        logging.error(f"Failed to download {filename}: {e}")
        return None


def download_shard(
    repo_id: str,
    dataset_name: str,
    shard_id: int,
    output_dir: Path,
    resume: bool = True,
) -> bool:
    """
    Download a single shard.
    
    Args:
        repo_id: HuggingFace repository ID
        dataset_name: Name of the dataset directory
        shard_id: Shard index (0-1039)
        output_dir: Output directory
        resume: Whether to resume partial downloads
        
    Returns:
        True if successful, False otherwise
    """
    shard_filename = f"{dataset_name}/shard-{shard_id:06d}.tar"
    result = download_file(repo_id, shard_filename, output_dir, resume=resume)
    return result is not None


def download_metadata(
    repo_id: str,
    dataset_name: str,
    metadata_files: List[str],
    output_dir: Path,
) -> bool:
    """
    Download metadata files for a dataset.
    
    Args:
        repo_id: HuggingFace repository ID
        dataset_name: Name of the dataset directory
        metadata_files: List of metadata filenames
        output_dir: Output directory
        
    Returns:
        True if all metadata files downloaded successfully
    """
    success = True
    for metadata_file in metadata_files:
        filename = f"{dataset_name}/{metadata_file}"
        result = download_file(repo_id, filename, output_dir, resume=False)
        if result is None:
            success = False
            logging.error(f"Failed to download metadata: {metadata_file}")
        else:
            logging.info(f"Downloaded metadata: {metadata_file}")
    return success


def get_downloaded_shards(dataset_dir: Path) -> set:
    """
    Get set of already downloaded shard indices.
    
    Args:
        dataset_dir: Directory containing the dataset
        
    Returns:
        Set of shard indices that are already downloaded
    """
    if not dataset_dir.exists():
        return set()
    
    downloaded = set()
    for shard_file in dataset_dir.glob("shard-*.tar"):
        try:
            # Extract shard number from filename like "shard-000042.tar"
            shard_num = int(shard_file.stem.split("-")[1])
            downloaded.add(shard_num)
        except (IndexError, ValueError):
            logging.warning(f"Unexpected shard filename format: {shard_file.name}")
    
    return downloaded


def download_dataset(
    dataset_key: str,
    output_dir: Path,
    num_workers: int = 4,
    resume: bool = True,
    shard_start: int = 0,
    shard_end: Optional[int] = None,
    skip_metadata: bool = False,
):
    """
    Download a complete MegaPose dataset.
    
    Args:
        dataset_key: Dataset key (e.g., "gso-fixed", "shapenet-fixed")
        output_dir: Output directory
        num_workers: Number of parallel download workers
        resume: Whether to resume partial downloads
        shard_start: Starting shard index (inclusive)
        shard_end: Ending shard index (exclusive), None for all shards
        skip_metadata: Skip downloading metadata files
    """
    config = DATASETS[dataset_key]
    dataset_name = config["name"]
    num_shards = config["num_shards"]
    
    # Determine shard range
    if shard_end is None:
        shard_end = num_shards
    shard_end = min(shard_end, num_shards)
    
    logging.info(f"Downloading {dataset_name}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Shard range: {shard_start} to {shard_end-1}")
    logging.info(f"Number of workers: {num_workers}")
    
    # Create output directory
    dataset_dir = output_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Download metadata files first
    if not skip_metadata:
        logging.info("Downloading metadata files...")
        download_metadata(
            REPO_ID,
            dataset_name,
            config["metadata_files"],
            output_dir,
        )
    
    # Check for already downloaded shards if resuming
    downloaded_shards = set()
    if resume:
        downloaded_shards = get_downloaded_shards(dataset_dir)
        if downloaded_shards:
            logging.info(f"Found {len(downloaded_shards)} already downloaded shards")
    
    # Prepare list of shards to download
    shards_to_download = [
        i for i in range(shard_start, shard_end)
        if i not in downloaded_shards
    ]
    
    if not shards_to_download:
        logging.info("All shards already downloaded!")
        return
    
    logging.info(f"Downloading {len(shards_to_download)} shards...")
    
    # Download shards in parallel with progress bar
    failed_shards = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all download tasks
        future_to_shard = {
            executor.submit(
                download_shard,
                REPO_ID,
                dataset_name,
                shard_id,
                output_dir,
                resume,
            ): shard_id
            for shard_id in shards_to_download
        }
        
        # Process completed downloads with progress bar
        with tqdm(total=len(shards_to_download), desc="Downloading shards") as pbar:
            for future in as_completed(future_to_shard):
                shard_id = future_to_shard[future]
                try:
                    success = future.result()
                    if not success:
                        failed_shards.append(shard_id)
                        logging.error(f"Failed to download shard {shard_id:06d}")
                except Exception as e:
                    failed_shards.append(shard_id)
                    logging.error(f"Exception downloading shard {shard_id:06d}: {e}")
                finally:
                    pbar.update(1)
    
    # Report results
    if failed_shards:
        logging.warning(f"Failed to download {len(failed_shards)} shards:")
        logging.warning(f"Failed shard IDs: {sorted(failed_shards)}")
    else:
        logging.info(f"Successfully downloaded all {len(shards_to_download)} shards!")


def main():
    parser = argparse.ArgumentParser(
        description="Download MegaPose datasets from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download GSO dataset to default location
  python download_megapose.py --dataset gso
  
  # Download both datasets with 8 parallel workers
  python download_megapose.py --dataset both --num-workers 8
  
  # Download specific shard range
  python download_megapose.py --dataset gso --shard-start 0 --shard-end 100
  
  # Resume interrupted download
  python download_megapose.py --dataset shapenet --resume
        """,
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["gso", "shapenet", "both"],
        required=True,
        help="Dataset to download",
    )
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./local_data/webdatasets"),
        help="Output directory (default: ./local_data/webdatasets)",
    )
    
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of parallel download workers (default: 4)",
    )
    
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted downloads (skip already downloaded shards)",
    )
    
    parser.add_argument(
        "--shard-start",
        type=int,
        default=0,
        help="Starting shard index (default: 0)",
    )
    
    parser.add_argument(
        "--shard-end",
        type=int,
        default=None,
        help="Ending shard index, exclusive (default: all shards)",
    )
    
    parser.add_argument(
        "--skip-metadata",
        action="store_true",
        help="Skip downloading metadata files",
    )
    
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Determine which datasets to download
    datasets_to_download = []
    if args.dataset == "both":
        datasets_to_download = ["gso", "shapenet"]
    else:
        datasets_to_download = [args.dataset]
    
    # Download each dataset
    for dataset_key in datasets_to_download:
        try:
            download_dataset(
                dataset_key=dataset_key,
                output_dir=args.output_dir,
                num_workers=args.num_workers,
                resume=args.resume,
                shard_start=args.shard_start,
                shard_end=args.shard_end,
                skip_metadata=args.skip_metadata,
            )
        except KeyboardInterrupt:
            logging.info("Download interrupted by user")
            sys.exit(1)
        except Exception as e:
            logging.error(f"Error downloading {dataset_key}: {e}")
            sys.exit(1)
    
    logging.info("Download complete!")


if __name__ == "__main__":
    main()
