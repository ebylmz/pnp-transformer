"""
PyTorch Lightning DataModule for MegaPose training.

Supports training on one or more MegaPose splits (GSO, ShapeNet, or both)
with configurable per-split train/val shard partitioning.
"""
import random
import functools
from itertools import chain
from typing import Dict, Iterator, List, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, IterableDataset
from pathlib import Path

from pnp_transformer.data.megapose_scene_dataset import MegaPoseSceneDataset, megapose_collate_fn
from pnp_transformer.data.bop_val_dataset import BOPValDataset


class InterleavedIterableDataset(IterableDataset):
    """Randomly interleave samples from multiple infinite IterableDatasets.

    Each constituent dataset must yield infinitely (e.g. backed by
    ``wds.ResampledShards``).  At each step a dataset is chosen
    uniformly at random and the next sample is drawn from it.  This
    ensures all datasets contribute equally throughout training,
    regardless of their relative sizes.

    Inspired by MegaPose's ``IterableMultiSceneDataset``.

    When a single dataset is provided the random-selection overhead is
    skipped and samples are yielded directly.
    """

    def __init__(self, datasets: List[IterableDataset]):
        super().__init__()
        if not datasets:
            raise ValueError("InterleavedIterableDataset requires at least one dataset.")
        self.datasets = datasets

    def __iter__(self) -> Iterator[Dict]:
        if len(self.datasets) == 1:
            yield from self.datasets[0]
            return

        rng = random.Random()  # fresh entropy per epoch / worker
        iterators = [iter(d) for d in self.datasets]
        while True:
            idx = rng.randint(0, len(iterators) - 1)
            yield next(iterators[idx])


class MegaPoseDataModule(pl.LightningDataModule):
    """DataModule for MegaPose training over one or more dataset splits.

    Each entry in ``splits`` describes one dataset split (e.g. GSO or ShapeNet).
    All active splits are loaded in parallel and interleaved during training.

    Args:
        splits: List of split configuration dicts, each containing:
            - ``name``          (str)  - human-readable label, e.g. "gso"
            - ``webdataset_dir`` (str) - directory with shard-*.tar files
            - ``template_dir``  (str)  - pre-rendered template directory
            - ``models_json``   (str)  - path to the split's model-mapping JSON
        batch_size: Batch size for training and validation.
        min_visib_fract: Minimum visibility fraction for an object to be included in the dataset.
        num_workers: Number of DataLoader workers.
        crop_size: Target crop size (224 for DINO).
        patch_size: DINO patch size (default: 16).
        seed: Random seed for reproducible shard shuffling.
        train_shard_ratio: Fraction of shards used for training within each
            split (the remainder goes to validation).  Ignored when
            ``bop_val_source`` is provided — in that case all shards train.
        apply_rgb_augmentation: Apply photometric augmentations to training images.
        apply_depth_augmentation: Apply depth augmentations to training images.
        bop_val_source: Path to a BOP dataset directory for validation.
            When provided the split shards are not used for validation.
        bop_val_config: Optional dict of configuration parameters for BOPValDataset.
        models_info_path: Optional fallback path to a models_info.json with mm
            diameters.  Applied to all splits.
    """

    def __init__(
        self,
        splits: List[Dict],
        batch_size: int = 32,
        num_workers: int = 4,
        crop_size: int = 224,
        patch_size: int = 16,
        min_visib_fract: float = 0.1,
        max_objects_per_image: int = 32,
        seed: int = 42,
        train_shard_ratio: float = 0.8,
        apply_rgb_augmentation: bool = False,
        apply_depth_augmentation: bool = False,
        bop_val_source: Optional[str] = None,
        bop_val_config: Optional[dict] = None,
        models_info_path: Optional[str] = None,
        apply_jitter_augmentation: bool = False,
        jitter_sigma_px: float = 4.0,
        jitter_fraction: float = 0.4,
        cache_size: int = 300,
        shuffle_buffer_size: int = 1000,
        calc_gt_corres: bool = True,
    ):
        super().__init__()

        if not splits:
            raise ValueError("MegaPoseDataModule requires at least one entry in 'splits'.")

        self.splits = splits
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.crop_size = crop_size
        self.patch_size = patch_size
        self.min_visib_fract = min_visib_fract
        self.max_objects_per_image = max_objects_per_image
        self.seed = seed
        self.train_shard_ratio = train_shard_ratio
        self.apply_rgb_augmentation = apply_rgb_augmentation
        self.apply_depth_augmentation = apply_depth_augmentation
        self.bop_val_source = bop_val_source
        self.bop_val_config = bop_val_config
        self.models_info_path = models_info_path
        self.cache_size = cache_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.apply_jitter_augmentation = apply_jitter_augmentation
        self.jitter_sigma_px = jitter_sigma_px
        self.jitter_fraction = jitter_fraction
        self.calc_gt_corres = calc_gt_corres

        # Per-split shard index lists populated below
        self._split_train_shards: List[List[int]] = []
        self._split_val_shards: List[List[int]] = []

        # Partition shards for each split
        for split_cfg in splits:
            shard_files = sorted(Path(split_cfg["webdataset_dir"]).glob("shard-*.tar"))
            num_shards = len(shard_files)

            if num_shards == 0:
                raise ValueError(
                    f"No shard files found in {split_cfg['webdataset_dir']} "
                    f"(split: {split_cfg['name']})"
                )

            shard_indices = list(range(num_shards))
            random.Random(seed).shuffle(shard_indices)

            if bop_val_source is not None:
                # All shards go to training when an external val set is provided
                train_shards = shard_indices
                val_shards = []
            else:
                n_train = max(1, int(num_shards * train_shard_ratio))
                train_shards = shard_indices[:n_train]
                val_shards = shard_indices[n_train:]

            self._split_train_shards.append(train_shards)
            self._split_val_shards.append(val_shards)

            name = split_cfg["name"]
            if bop_val_source is not None:
                print(f"[{name}] Total shards: {num_shards} | Train: {len(train_shards)} | Val: BOP external")
            else:
                print(f"[{name}] Total shards: {num_shards} | Train: {len(train_shards)} | Val: {len(val_shards)}")

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def setup(self, stage=None):
        """Instantiate per-split datasets and wrap them in an interleaver."""

        # --- Training datasets (one per split) ---
        train_datasets = []
        for split_cfg, train_shards in zip(self.splits, self._split_train_shards):
            ds = MegaPoseSceneDataset(
                webdataset_dir=split_cfg["webdataset_dir"],
                template_dir=split_cfg["template_dir"],
                models_json=split_cfg["models_json"],
                crop_size=self.crop_size,
                min_visib_fract=self.min_visib_fract,
                max_objects_per_image=self.max_objects_per_image,
                shard_ids=train_shards,
                apply_rgb_augmentation=self.apply_rgb_augmentation,
                apply_depth_augmentation=self.apply_depth_augmentation,
                models_info_path=self.models_info_path,
                split_name=split_cfg["name"],
                cache_size=self.cache_size,
                shuffle_buffer_size=self.shuffle_buffer_size,
            )
            train_datasets.append(ds)

        self.train_dataset = (
            train_datasets[0]
            if len(train_datasets) == 1
            else InterleavedIterableDataset(train_datasets)
        )

        # --- Validation dataset ---
        if self.bop_val_source is not None:
            cfg = self.bop_val_config or {}
            self.val_dataset = BOPValDataset(
                dataset_root=self.bop_val_source,
                template_dir=cfg.get("template_dir", self.splits[0]["template_dir"]),
                split=cfg.get("split", "test"),
                crop_size=self.crop_size,
                min_visib_fract=cfg.get("min_visib_fract", 0.1),
                max_samples=cfg.get("max_samples", 1024),
                seed=cfg.get("seed", self.seed),
            )
        else:
            val_datasets = []
            for split_cfg, val_shards in zip(self.splits, self._split_val_shards):
                if not val_shards:
                    continue
                ds = MegaPoseSceneDataset(
                    webdataset_dir=split_cfg["webdataset_dir"],
                    template_dir=split_cfg["template_dir"],
                    models_json=split_cfg["models_json"],
                    crop_size=self.crop_size,
                    min_visib_fract=self.min_visib_fract,
                    max_objects_per_image=self.max_objects_per_image,
                    shard_ids=val_shards,
                    apply_rgb_augmentation=False,
                    apply_depth_augmentation=False,
                    models_info_path=self.models_info_path,
                    split_name=split_cfg["name"],
                    cache_size=self.cache_size,
                    shuffle_buffer_size=self.shuffle_buffer_size,
                )
                val_datasets.append(ds)

            if not val_datasets:
                raise ValueError(
                    "No validation shards available and no bop_val_source configured. "
                    "Increase train_shard_ratio < 1.0 or provide a bop_val_source."
                )

            self.val_dataset = (
                val_datasets[0]
                if len(val_datasets) == 1
                else InterleavedIterableDataset(val_datasets)
            )

    def _make_collate(self):
        return functools.partial(
            megapose_collate_fn,
            crop_size=self.crop_size,
            patch_size=self.patch_size,
            apply_jitter_augmentation=self.apply_jitter_augmentation,
            jitter_sigma_px=self.jitter_sigma_px,
            jitter_fraction=self.jitter_fraction,
            calc_gt_corres=self.calc_gt_corres,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=self._make_collate(),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            collate_fn=self._make_collate(),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )
