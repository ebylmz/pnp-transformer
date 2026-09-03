"""
BOP Validation Dataset for training-time validation.

Uses GT masks + GT poses from a BOP dataset (e.g. YCBV) to produce
(query, template) pairs that are batch-compatible with MegaPoseSceneDataset.
The same megapose_collate_fn is reused. Some features: 
- Deterministic: same fixed subset every validation run
- Real images: tests sim-to-real generalisation
- GT masks: exact object boundaries, no CNOS noise
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from torch.utils.data import Dataset

from pnp_transformer.data.bop_dataset import BOPDataset
from pnp_transformer.utils.data_utils import crop_resize_pad


class BOPValDataset(Dataset):
    """
    BOP dataset wrapper for training-time validation.

    Loads real RGB-D images with GT masks and GT poses from a BOP dataset,
    finds the nearest pre-rendered template for each instance, and returns
    dicts in the same format as MegaPoseSceneDataset._create_sample so that
    megapose_collate_fn works without modification.

    Args:
        dataset_root: Path to BOP dataset root (e.g. data/bop_datasets/ycbv).
        template_dir: Path to onboarding templates for the same dataset
                      (e.g. data/onboarding/ycbv). Must contain:
                        - template_poses.npy  (N_templates, 4, 4) camera W2C
                        - camera_config.json  fx, fy, cx, cy
                        - obj_{id:06d}/rgb/{view:04d}.png
                        - obj_{id:06d}/depth/{view:04d}.png
                        - obj_{id:06d}/mask/{view:04d}.png
        split: BOP dataset split to use (default: "test").
        crop_size: Target crop size in pixels (must match training, default 224).
        min_visib_fract: Minimum visibility fraction to include an instance.
        max_samples: If set, subsample this many instances uniformly from the
                     full list for a fixed, fast validation set.
                     None = use all instances (filtered by test_targets_bop19.json).
        seed: Random seed used only when max_samples is set.
    """

    def __init__(
        self,
        dataset_root: str,
        template_dir: str,
        split: str = "test",
        crop_size: int = 224,
        min_visib_fract: float = 0.1,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        self.dataset_root = Path(dataset_root)
        self.template_dir = Path(template_dir)
        self.crop_size = crop_size

        models_info_path = self.dataset_root / "models" / "models_info.json"
        self.models_info = None
        if models_info_path.exists():
            with open(models_info_path) as f:
                self.models_info = json.load(f)

        # Load template camera poses (shared across all objects)
        template_poses_path = self.template_dir / "template_poses.npy"
        self.template_camera_w2c = np.load(template_poses_path)
        print(f"BOPValDataset: loaded {len(self.template_camera_w2c)} template poses")

        with open(self.template_dir / "camera_config.json") as f:
            cam_cfg = json.load(f)
        self.template_K = np.array([
            [cam_cfg["fx"], 0.0,           cam_cfg["cx"]],
            [0.0,           cam_cfg["fy"], cam_cfg["cy"]],
            [0.0,           0.0,           1.0          ],
        ], dtype=np.float64)

        # Build sample list via BOPDataset (GT-mask mode)
        # BOPDataset with use_gt_mask=True scans scene_gt.json and stores
        # one entry per annotation: {scene_id, im_id, obj_id, ann_idx, score}.
        self._bop = BOPDataset(
            dataset_root=str(dataset_root),
            detections_path="",   # unused in GT-mask mode
            split=split,
            load_gt=True,         # we need GT pose for correspondence labels
            use_gt_mask=True,
        )

        # Filter by test_targets_bop19.json (if present)
        targets_path = self.dataset_root / "test_targets_bop19.json"
        if targets_path.exists():
            # TODO: Keep this filtering logic in BOPDataset
            with open(targets_path) as f:
                targets = json.load(f)
            target_keys = {
                (int(t["scene_id"]), int(t["im_id"]), int(t["obj_id"]))
                for t in targets
            }
            before = len(self._bop.detections)
            self._bop.detections = [
                s for s in self._bop.detections
                if (s["scene_id"], s["im_id"], s["obj_id"]) in target_keys
            ]
            print(
                f"BOPValDataset: filtered by test_targets_bop19.json "
                f"{before} -> {len(self._bop.detections)} samples"
            )
        else:
            print("BOPValDataset: no test_targets_bop19.json found, using all GT samples")

        # BOPDataset's _build_gt_samples does not apply visibility filtering,
        # so we do it here using scene_gt_info.json when available.
        # NOTE: This filtering may not be necessary since, targets in test_targets_bop19.json are already filtered by visibility.
        self._bop.detections = self._filter_by_visibility(min_visib_fract)
        print(f"BOPValDataset: {len(self._bop.detections)} samples after visibility filter")

        # Optionally subsample for a fixed fast validation set
        if max_samples is not None and len(self._bop.detections) > max_samples:
            rng = random.Random(seed)
            self._bop.detections = rng.sample(self._bop.detections, max_samples)
            print(f"BOPValDataset: subsampled to {len(self._bop.detections)} samples (seed={seed})")

        print(f"BOPValDataset: final size = {len(self._bop.detections)} samples")


    def _filter_by_visibility(self, min_visib_fract: float) -> List[Dict]:
        """Filter detections by visibility fraction using scene_gt_info.json."""
        # Cache scene_gt_info per scene
        gt_info_cache: Dict[int, Dict] = {}

        kept = []
        for sample in self._bop.detections:
            scene_id = sample["scene_id"]
            im_id    = sample["im_id"]
            ann_idx  = sample["ann_idx"]

            if scene_id not in gt_info_cache:
                info_path = (
                    self.dataset_root
                    / self._bop.split
                    / f"{scene_id:06d}"
                    / "scene_gt_info.json"
                )
                if info_path.exists():
                    with open(info_path) as f:
                        gt_info_cache[scene_id] = json.load(f)
                else:
                    gt_info_cache[scene_id] = {}

            gt_info = gt_info_cache[scene_id]
            infos_for_image = gt_info.get(str(im_id), [])

            if ann_idx < len(infos_for_image):
                visib = float(infos_for_image[ann_idx].get("visib_fract", 1.0))
            else:
                visib = 1.0  # no info available, just keep

            if visib >= min_visib_fract:
                kept.append(sample)

        return kept

    # TODO Keep these in a shared file
    # Template helpers (mirrors MegaPoseSceneDataset)

    def _opencv_to_opengl_rotation(self, R: np.ndarray) -> np.ndarray:
        """Convert rotation from OpenCV to OpenGL coordinate system."""
        flip = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        if R.ndim == 2:
            return flip @ R
        return np.einsum("ij,bjk->bik", flip, R)

    def _find_nearest_template(self, R_cam_obj: np.ndarray) -> int:
        """Find nearest template by z-axis direction comparison in OpenGL space."""
        query_loc = self._opencv_to_opengl_rotation(R_cam_obj)[2, :3]

        if not hasattr(self, "_template_opengl_locations"):
            template_R = self.template_camera_w2c[:, :3, :3]
            template_R_gl = np.stack(
                [self._opencv_to_opengl_rotation(r) for r in template_R]
            )
            self._template_opengl_locations = template_R_gl[:, 2, :]  # (N, 3)

        dists = np.linalg.norm(query_loc - self._template_opengl_locations, axis=1)
        return int(np.argmin(dists))

    def _load_template(self, obj_id: int, template_idx: int) -> Dict:
        """Load a rendered template — same as MegaPoseSceneDataset._load_template."""
        model_dir = self.template_dir / f"obj_{obj_id:06d}"

        rgb_path = model_dir / "rgb" / f"{template_idx:04d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)

        depth_path = model_dir / "depth" / f"{template_idx:04d}.png"
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

        mask_path = model_dir / "mask" / f"{template_idx:04d}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0

        surface_points_path = model_dir / "surface_points.npy"
        surface_points = np.load(surface_points_path)

        ys, xs = np.where(mask)
        if len(xs) == 0:
            bbox = [0, 0, rgb.shape[1], rgb.shape[0]]
        else:
            bbox = [
                int(xs.min()), int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            ]

        return {
            "rgb":          rgb,
            "depth":        depth,
            "mask":         mask,
            "bbox":         bbox,
            "K":            self.template_K.copy(),
            "camera_w2c":   self.template_camera_w2c[template_idx],
            "surface_points": surface_points,
        }


    def __len__(self) -> int:
        return len(self._bop.detections)

    def __getitem__(self, idx: int) -> Dict:
        """
        Return a dict in the same format as MegaPoseSceneDataset._create_sample
        so that megapose_collate_fn (which computes patch labels and 3D points)
        can be reused without modification.
        """
        # Load RGB, depth, mask, camera_K, GT pose via BOPDataset
        sample = self._bop[idx]

        if sample.get("gt_pose") is None:
            # Skip samples without GT pose (shouldn't happen in GT mode,
            # but be defensive and return the next valid sample instead).
            return self.__getitem__((idx + 1) % len(self))

        obj_id   = sample["obj_id"]
        R_cam    = sample["gt_pose"]["R"]            # (3, 3)
        t_cam    = sample["gt_pose"]["t"]            # (3,) in metres
        camera_K = sample["camera_K"]               # (3, 3)
        rgb      = sample["rgb"]                     # (H, W, 3) uint8
        depth    = sample["depth"]                   # (H, W) float32 in metres
        mask     = sample["mask"]                    # (H, W) uint8 binary
        bbox     = sample["bbox"]                    # [x, y, w, h]

        # ── Find and load nearest template ────────────────────────────────────
        template_idx  = self._find_nearest_template(R_cam)
        template_data = self._load_template(obj_id, template_idx)

        # ── Crop + resize query and template ─────────────────────────────────
        query_rgb_crop, query_M = crop_resize_pad(
            rgb, bbox, self.crop_size
        )
        query_mask_crop, _ = crop_resize_pad(
            mask.astype(np.uint8), bbox, self.crop_size
        )
        query_mask_crop = query_mask_crop > 0

        template_rgb_crop, template_M = crop_resize_pad(
            template_data["rgb"], template_data["bbox"], self.crop_size
        )
        template_mask_crop, _ = crop_resize_pad(
            template_data["mask"].astype(np.uint8),
            template_data["bbox"],
            self.crop_size,
        )
        template_mask_crop = template_mask_crop > 0

        # ── GT pose matrix (query M2C) ────────────────────────────────────────
        query_object_m2c = np.eye(4, dtype=np.float32)
        query_object_m2c[:3, :3] = R_cam
        query_object_m2c[:3, 3]  = t_cam

        # query_camera_w2c: identity because BOP's scene_gt gives M2C directly
        # and compute_correspondences only uses query_object_m2c internally
        # (query_camera_w2c is accepted but unused in the computation).
        # TODO: This is not correct. We should use the camera_w2c from the dataset. But it is not being used in the pipeline for now.
        query_camera_w2c = np.eye(4, dtype=np.float32)

        return {
            # Query
            "query_rgb":          query_rgb_crop,
            "query_depth_full":   depth,
            "query_mask":         query_mask_crop,
            "query_K":            camera_K,
            "query_M":            query_M,
            "query_camera_w2c":   query_camera_w2c,
            "query_object_m2c":   query_object_m2c,
            "camera_depth_scale": 1.0,       # depth already converted to metres
            # Template
            "template_rgb":          template_rgb_crop,
            "template_depth_full":   template_data["depth"],
            "template_mask":         template_mask_crop,
            "template_K":            template_data["K"],
            "template_M":            template_M,
            "template_camera_w2c":   template_data["camera_w2c"],
            # 3D Surface points
            "surface_points": template_data["surface_points"],
            # Metadata
            "template_idx": template_idx,
            "object_id":    obj_id,
            "scene_id":     f"{sample['scene_id']:06d}_{sample['im_id']:06d}",
        }
