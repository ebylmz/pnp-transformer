"""
BOP Dataset for inference evaluation.

This module provides a PyTorch Dataset for loading BOP-formatted data
with CNOS detections (or ground-truth masks) for 6D pose estimation inference.

See https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md for more information about the BOP dataset format.
"""

import os
import json
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from torch.utils.data import Dataset, DataLoader
from pycocotools import mask as mask_utils

try:
    from bop_toolkit_lib import pycoco_utils
except ImportError:
    print("Warning! Cannot import bop_toolkit_lib")
    pycoco_utils = None

from pathlib import Path


def load_test_targets(
    dataset_root: str,
    filename: str = "test_targets_bop19.json",
) -> Optional[List[Dict]]:
    """
    Load official BOP test targets (e.g. for 6D Localization Task 4).

    Args:
        dataset_root: Path to BOP dataset root.
        filename: Targets file name (default: test_targets_bop19.json).

    Returns:
        List of target dicts with scene_id, im_id, obj_id (int), and optionally
        inst_count. Returns None if the file does not exist.
    """
    path = Path(dataset_root) / filename
    if not path.exists():
        return None
    with open(path, "r") as f:
        raw = json.load(f)
    if not raw:
        return None
    targets = []
    for t in raw:
        targets.append({
            "scene_id": int(t["scene_id"]),
            "im_id": int(t["im_id"]),
            "obj_id": int(t["obj_id"]),
            "inst_count": int(t["inst_count"]),
        })
    return targets


class BOPDataset(Dataset):
    """
    PyTorch Dataset for BOP benchmark format with CNOS detections or GT masks.
    
    This dataset loads RGB images, depth maps, object masks, camera intrinsics,
    and optionally ground-truth poses from BOP dataset format.

    When ``use_gt_mask=False`` (default), each item corresponds to one CNOS
    detection and the mask/bbox come from that detection.

    When ``use_gt_mask=True``, CNOS detections are ignored entirely.  The
    dataset is built from ``scene_gt.json``; each item corresponds to one GT
    object instance.  The binary mask is loaded from ``mask_visib/`` and the
    bounding box is derived from that mask.  All downstream processing (crop,
    normalisation, template matching, pose estimation) is identical to the
    CNOS path.
    
    BOP Format Details:
    - Coordinate System: OpenCV convention (Z-forward, X-right, Y-down)
    - Depth: Stored in PNG files, depth_scale converts to millimeters
    - Poses: cam_R_m2c (3x3 rotation), cam_t_m2c (3x1 translation in mm)
    - Camera: cam_K (3x3 intrinsics matrix flattened row-wise)
    
    Args:
        dataset_root: Path to BOP dataset (e.g., 'data/bop_datasets/lmo')
        detections_path: Path to CNOS detection JSON file (ignored when
            ``use_gt_mask=True``, but kept for API compatibility).
        split: Dataset split ('test' or 'train')
        load_gt: Whether to load ground-truth poses (for evaluation)
        preloaded_detections: Pre-filtered detections to use instead of loading
            from ``detections_path`` (CNOS mode only).
        use_gt_mask: If True, build the sample list from scene_gt.json and load
            binary masks from mask_visib/ instead of using CNOS detections.
        file_ext: File extension for RGB and depth images (default: 'png').
                  Note: file extension is 'tif' for itodd dataset.
    """
    
    def __init__(
        self,
        dataset_root: str,
        detections_path: str,
        split: str = "test",
        load_gt: bool = True,
        preloaded_detections: Optional[List[Dict]] = None,
        use_gt_mask: bool = False,
        file_ext: str = "png",
    ):
        """Initialize BOP dataset with CNOS detections or GT masks."""
        self.dataset_root = dataset_root
        self.split = split
        self.load_gt = load_gt
        self.use_gt_mask = use_gt_mask
        self.file_ext = file_ext
        
        # Cache for scene data (loaded lazily)
        self._scene_gt_cache = {}
        self._scene_camera_cache = {}

        if use_gt_mask:
            # Build sample list from scene GT annotations, ignoring CNOS
            print("use_gt_mask=True: building sample list from ground-truth annotations")
            self.detections = self._build_gt_samples()
            print(f"Built {len(self.detections)} GT-mask samples")
        else:
            # Load CNOS detections (or use preloaded)
            if preloaded_detections is not None:
                print(f"Using {len(preloaded_detections)} preloaded detections")
                self.detections = preloaded_detections
            else:
                print(f"Loading CNOS detections from {detections_path}...")
                with open(detections_path, 'r') as f:
                    self.detections = json.load(f)
                print(f"Loaded {len(self.detections)} detections")
        
    def _build_gt_samples(self) -> List[Dict]:
        """
        Scan all scene directories in ``self.split`` and build a flat list of
        sample descriptors, one entry per GT object instance.

        Each descriptor contains:
            scene_id, im_id, obj_id, ann_idx (0-based instance index within the
            image), score (always 1.0 for GT).

        The actual image / mask data is loaded lazily in ``__getitem__``.
        """
        split_dir = Path(self.dataset_root) / self.split
        samples: List[Dict] = []

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}"
            )

        # Iterate over all scene sub-directories (e.g. 000001, 000002, …)
        scene_dirs = sorted(split_dir.iterdir())
        for scene_dir in scene_dirs:
            if not scene_dir.is_dir():
                continue
            try:
                scene_id = int(scene_dir.name)
            except ValueError:
                continue  # skip non-numeric entries

            gt_path = scene_dir / "scene_gt.json"
            if not gt_path.exists():
                continue

            with open(gt_path, "r") as f:
                scene_gt = json.load(f)
            # Cache while we're at it
            self._scene_gt_cache[scene_id] = scene_gt

            for im_id_str, annos in scene_gt.items():
                im_id = int(im_id_str)
                for ann_idx, anno in enumerate(annos):
                    samples.append({
                        "scene_id": scene_id,
                        "im_id": im_id,
                        "obj_id": int(anno["obj_id"]),
                        "ann_idx": ann_idx,  # 0-based index into the anno list
                        "score": 1.0,        # perfect confidence for GT
                    })

        return samples
            
    def _load_scene_gt(self, scene_id: int) -> Dict:
        """
        Load ground-truth annotations for a scene.
        
        Args:
            scene_id: Scene ID
            
        Returns:
            Dictionary mapping image_id (str) to list of object annotations
        """
        if scene_id in self._scene_gt_cache:
            return self._scene_gt_cache[scene_id]
            
        scene_dir = os.path.join(
            self.dataset_root,
            self.split,
            f"{scene_id:06d}"
        )
        gt_path = os.path.join(scene_dir, "scene_gt.json")
        
        if os.path.exists(gt_path):
            with open(gt_path, 'r') as f:
                scene_gt = json.load(f)
            self._scene_gt_cache[scene_id] = scene_gt
            return scene_gt
        else:
            return {}
    
    def _load_scene_camera(self, scene_id: int) -> Dict:
        """
        Load camera parameters for a scene.
        
        Args:
            scene_id: Scene ID
            
        Returns:
            Dictionary mapping image_id (str) to camera parameters
        """
        if scene_id in self._scene_camera_cache:
            return self._scene_camera_cache[scene_id]
            
        scene_dir = os.path.join(
            self.dataset_root,
            self.split,
            f"{scene_id:06d}"
        )
        camera_path = os.path.join(scene_dir, "scene_camera.json")
        
        with open(camera_path, 'r') as f:
            scene_camera = json.load(f)
        self._scene_camera_cache[scene_id] = scene_camera
        return scene_camera
    
    def __len__(self) -> int:
        """Return number of samples (detections or GT instances)."""
        return len(self.detections)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing:
                - rgb: RGB image (H, W, 3) uint8 [0-255]
                - depth: Depth map (H, W) float32 in meters
                - mask: Object mask (H, W) uint8 binary
                - bbox: Bounding box [x, y, w, h] (top-left + width/height)
                - camera_K: Camera intrinsics (3, 3)
                - obj_id: Object ID
                - scene_id: Scene ID
                - im_id: Image ID
                - score: Detection confidence score (1.0 for GT mode)
                - gt_pose: Ground-truth pose (if load_gt=True), dict with 'R' and 't'
        """
        entry = self.detections[idx]

        scene_id = entry['scene_id']
        score    = entry['score']

        if self.use_gt_mask:
            return self._getitem_gt(entry, scene_id, score)
        else:
            return self._getitem_cnos(entry, scene_id, score)

    # ------------------------------------------------------------------
    # Private helpers: one path per mask source
    # ------------------------------------------------------------------

    def _load_rgb_depth(self, scene_id: int, im_id: int, file_ext: str = "png") -> Tuple[np.ndarray, np.ndarray]:
        """Load RGB and raw depth values for a given scene/image.

        Returns depth as raw uint16-cast float32 values WITHOUT any scale conversion.
        The caller (_build_sample) applies the per-image depth_scale from
        scene_camera.json to produce metres: depth_m = raw * depth_scale / 1000.
        """
        scene_dir = os.path.join(self.dataset_root, self.split, f"{scene_id:06d}")
        rgb_path   = os.path.join(scene_dir, "rgb",   f"{im_id:06d}.{file_ext}")
        depth_path = os.path.join(scene_dir, "depth", f"{im_id:06d}.{file_ext}")

        rgb = cv2.imread(rgb_path)
        if rgb is None:
            raise ValueError(f"Could not load RGB image: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Could not load depth map: {depth_path}")
        # Return raw values — scale conversion happens in _build_sample
        depth = depth.astype(np.float32)

        return rgb, depth

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray) -> List[int]:
        """
        Compute [x, y, w, h] bounding box from a binary mask.

        Returns a full-image bbox if the mask is empty.
        """
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            h, w = mask.shape
            return [0, 0, w, h]
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        return [int(x_min), int(y_min),
                int(x_max - x_min + 1), int(y_max - y_min + 1)]

    def _getitem_cnos(self, detection: Dict, scene_id: int, score: float) -> Dict:
        """Return a sample using a CNOS detection as the mask/bbox source."""
        im_id  = detection['image_id']
        obj_id = detection['category_id']
        bbox   = detection['bbox']  # [x, y, w, h]

        # Load raw rgb and depth images without any preprocessing such as depth scaling
        rgb, depth = self._load_rgb_depth(scene_id, im_id, self.file_ext)

        # Decode segmentation mask from RLE (CNOS / COCO style)
        if 'segmentation' in detection and detection['segmentation'] is not None:
            rle = detection['segmentation']
            if pycoco_utils is not None:
                mask = pycoco_utils.rle_to_binary_mask(rle).astype(np.uint8)
            else:
                if isinstance(rle, dict) and 'counts' in rle and 'size' in rle:
                    mask = mask_utils.decode(rle).astype(np.uint8)
                else:
                    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
                    x, y, w, h = [int(v) for v in bbox]
                    mask[y:y+h, x:x+w] = 1
        else:
            print("No segmentation provided, using bbox")
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            x, y, w, h = [int(v) for v in bbox]
            mask[y:y+h, x:x+w] = 1

        return self._build_sample(
            rgb=rgb, depth=depth, mask=mask, bbox=bbox,
            scene_id=scene_id, im_id=im_id, obj_id=obj_id, score=score,
            ann_idx=None,
        )

    def _getitem_gt(self, entry: Dict, scene_id: int, score: float) -> Dict:
        """
        Return a sample using a GT annotation as the mask/bbox source.

        The binary mask is loaded from ``mask_visib/<im_id:06d>_<ann_idx:06d>.png``
        and the bounding box is derived from that mask.
        """
        im_id   = entry['im_id']
        obj_id  = entry['obj_id']
        ann_idx = entry['ann_idx']  # 0-based index in scene_gt[str(im_id)]

        # Load raw rgb and depth images without any preprocessing such as depth scaling
        rgb, depth = self._load_rgb_depth(scene_id, im_id, self.file_ext)

        # Load GT binary mask from mask_visib/
        scene_dir = os.path.join(self.dataset_root, self.split, f"{scene_id:06d}")
        mask_path = os.path.join(
            scene_dir, "mask_visib",
            f"{im_id:06d}_{ann_idx:06d}.png",
        )
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            raise ValueError(f"Could not load GT mask: {mask_path}")
        mask = (mask_img > 0).astype(np.uint8)

        # Derive bbox from mask (same logic used elsewhere in the codebase)
        bbox = self._bbox_from_mask(mask)

        return self._build_sample(
            rgb=rgb, depth=depth, mask=mask, bbox=bbox,
            scene_id=scene_id, im_id=im_id, obj_id=obj_id, score=score,
            ann_idx=ann_idx,
        )

    def _build_sample(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        bbox: List[int],
        scene_id: int,
        im_id: int,
        obj_id: int,
        score: float,
        ann_idx: Optional[int],
    ) -> Dict:
        """Assemble the final sample dict shared by both code paths."""
        # Load camera intrinsics
        # Scene camera contains w2c transformation of the camera
        scene_camera = self._load_scene_camera(scene_id)
        cam_params = scene_camera[str(im_id)]
        camera_K = np.array(cam_params['cam_K']).reshape(3, 3)

        # BOP spec: depth_mm = raw_png * depth_scale  (depth_scale from scene_camera.json)
        #           depth_m  = depth_mm / 1000
        # This is the single authoritative depth conversion — applied exactly once.
        depth_scale = float(cam_params.get('depth_scale', 1.0))
        depth = depth * depth_scale / 1000.0

        sample = {
            'rgb':      rgb,
            'depth':    depth,
            'mask':     mask,
            'bbox':     bbox,
            'camera_K': camera_K,
            'obj_id':   obj_id,
            'scene_id': scene_id,
            'im_id':    im_id,
            'score':    score,
        }

        # Load ground-truth pose if requested
        if self.load_gt:
            scene_gt = self._load_scene_gt(scene_id)
            gt_annos = scene_gt.get(str(im_id), [])

            if ann_idx is not None:
                # GT mode: we know the exact annotation index
                matching_anno = gt_annos[ann_idx] if ann_idx < len(gt_annos) else None
            else:
                # CNOS mode: find first annotation that matches obj_id
                # TODO: If there are multiple annotations with the same obj_id as it is the case in
                # IC-BIN dataset, this will only pick the first one. 
                matching_anno = next(
                    (a for a in gt_annos if a['obj_id'] == obj_id), None
                )

            if matching_anno is not None:
                R = np.array(matching_anno['cam_R_m2c']).reshape(3, 3)
                t = np.array(matching_anno['cam_t_m2c']) / 1000.0  # mm -> m
                sample['gt_pose'] = {'R': R, 't': t}
            else:
                sample['gt_pose'] = None

        return sample


def create_bop_dataloader(
    dataset_root: str,
    detections_path: str,
    split: str = "test",
    batch_size: int = 1,
    num_workers: int = 0,
    load_gt: bool = True
):
    """
    Create a DataLoader for BOP dataset.
    
    Args:
        dataset_root: Path to BOP dataset
        detections_path: Path to CNOS detection JSON
        split: Dataset split
        batch_size: Batch size (default 1 for inference)
        num_workers: Number of worker processes
        load_gt: Whether to load ground-truth poses
        
    Returns:
        torch.utils.data.DataLoader instance
    """
    
    dataset = BOPDataset(
        dataset_root=dataset_root,
        detections_path=detections_path,
        split=split,
        load_gt=load_gt
    )
    
    def collate_fn(batch):
        return batch  # Return list of dicts, don't stack
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle for deterministic evaluation
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return dataloader
