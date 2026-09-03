"""
MegaPose scene dataset for PosePipeline training.

Iterable dataset following GigaPose's approach for efficient large-scale loading.
"""

import io
import json
import random
import tarfile
from collections import deque
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import cv2
import imageio
import numpy as np
import torch
import webdataset as wds
from torch.utils.data import IterableDataset
from pnp_transformer.utils.transforms import invert_transform_matrix, convert_camera_convention
from pnp_transformer.utils.webdataset_utils import tarfile_to_samples
from pnp_transformer.data.augmentations import (
    Augmentation,
    PillowBlur,
    PillowSharpness,
    PillowContrast,
    PillowBrightness,
    PillowColor,
    DepthBlurTransform,
    DepthCorrelatedGaussianNoiseTransform,
    DepthEllipseDropoutTransform,
    DepthEllipseNoiseTransform,
    DepthGaussianNoiseTransform,
    DepthMissingTransform,
    DepthDropoutTransform,
)

try:
    from bop_toolkit_lib import pycoco_utils
except ImportError:
    print("Warning: bop_toolkit_lib not available, mask loading will fail")
    pycoco_utils = None

from pnp_transformer.data.correspondence import compute_correspondences
from pnp_transformer.utils.data_utils import compute_patch_centers, crop_resize_pad


class MegaPoseSceneDataset(IterableDataset):
    """
    MegaPose scene dataset for PnP-Transformer training.
    
    Iterable dataset that streams scenes from WebDataset tar shards
    and yields object instances on-demand.

    Supports both GSO and ShapeNet splits — the only difference is
    which ``models_json`` mapping file and ``template_dir`` are provided.
    """
    
    def __init__(
        self,
        webdataset_dir: str,
        template_dir: str,
        models_json: str,
        crop_size: int = 224,
        min_visib_fract: float = 0.1,
        shard_ids: Optional[List[int]] = None,
        apply_rgb_augmentation: bool = False,
        apply_depth_augmentation: bool = False,
        depth_augmentation_level: int = 1,
        max_objects_per_image: float = 32,
        min_area: Optional[float] = None,
        models_info_path: Optional[str] = None,
        split_name: str = "dataset",
        cache_size: int = 300,
        shuffle_buffer_size: int = 1000,
    ):
        """
        Initialize dataset.
        
        Args:
            webdataset_dir: Path to MegaPose WebDataset shards
            template_dir: Path to pre-rendered templates (e.g. data/onboarding/gso or data/onboarding/shapenet)
            models_json: Path to the split's model-mapping JSON (gso_models.json or shapenet_models.json)
            crop_size: Size to resize crops to (default: 224)
            min_visib_fract: Minimum visibility fraction (default: 0.1)
            shard_ids: Optional list of shard IDs to use (for train/val split)
            apply_rgb_augmentation: Apply RGB augmentations (default: False)
            apply_depth_augmentation: Apply depth augmentations (default: False)
            max_objects_per_image: Maximum number of objects to sample per image (default: 32)
            depth_augmentation_level: Depth augmentation level 0-2 (default: 1)
            min_area: Minimum bounding box area in pixels (default: None)
            models_info_path: Optional path to models_info.json (mm diameters) as fallback
            split_name: Human-readable label for this split used in log messages (e.g. "gso", "shapenet")
            cache_size: Number of template entries to cache per worker (default: 300, 0 to disable)
            shuffle_buffer_size: webdataset sample-level shuffle buffer (default: 1000)
        """
        self.split_name = split_name
        self.webdataset_dir = Path(webdataset_dir)
        self.template_dir = Path(template_dir)
        self.models_info: Optional[Dict] = None
        if models_info_path is not None:
            with open(models_info_path) as f:
                self.models_info = json.load(f)
        self.crop_size = crop_size
        self.min_visib_fract = min_visib_fract
        self.min_area = min_area
        self.shard_ids = shard_ids
        self.max_objects_per_image = max_objects_per_image
        self.shuffle_buffer_size = shuffle_buffer_size

        # Template cache (FIFO eviction)
        self._template_cache: Dict[Tuple[int, int], Dict] = {}
        self._template_cache_keys: deque = deque()
        self._cache_size = cache_size

        self.tar_file_extensions = [
            'rgb.jpg', 
            'depth.png', 
            'camera.json',   
            'gt.json', 
            'gt_info.json', 
            'mask_visib.json'
        ]
        
        # Load model mapping (obj_id ↔ dataset-specific ID).
        # The mapping is retained for reference but obj_id is read directly
        # from gt.json at sample-time, so this dict is not on the hot path.
        with open(models_json) as f:
            model_list = json.load(f)
        self.model_id_mapping = {m['obj_id']: m for m in model_list}
        
        # Load template camera W2C transformations (stored as W2C / M2C in OpenCV convention)
        # For templates: model at world origin, so W2C = M2C
        self.template_camera_w2c = np.load(self.template_dir / "template_poses.npy")
        print(f"Loaded {len(self.template_camera_w2c)} template camera W2C transformations (OpenCV)")
        
        # Keep template forward vectors in opengl convention for nearest template matching (in _find_nearest_template)
        template_opencv_R = self.template_camera_w2c[:, :3, :3]  # Nx3x3
        template_opengl_R = np.array([convert_camera_convention(R, is_c2w=False) for R in template_opencv_R])
        self._template_opengl_locations = template_opengl_R[:, 2, :]  # Nx3 (z-axis)

        # Load renderer config
        with open(self.template_dir / "renderer_config.json") as f:
            self.renderer_config = json.load(f)

        # Pre-load template camera intrinsics (shared across all templates)
        with open(self.template_dir / "camera_config.json") as f:
            camera_config = json.load(f)
        self._template_K = np.array([
            [camera_config['fx'], 0, camera_config['cx']],
            [0, camera_config['fy'], camera_config['cy']],
            [0, 0, 1]
        ])
        
        # Initialize RGB augmentations (following GigaPose & MegaPose)
        self.rgb_augmentations = []
        if apply_rgb_augmentation:
            # Below configuration is taken from CosyPose and it is used in many works e.g. MegaPose, GigaPose.
            self.rgb_augmentations += [
                Augmentation([
                    Augmentation(PillowBlur(factor_interval=(1, 3)), p=0.4),
                    Augmentation(PillowSharpness(factor_interval=(0.0, 50.0)), p=0.3),
                    Augmentation(PillowContrast(factor_interval=(0.2, 50.0)), p=0.3),
                    Augmentation(PillowBrightness(factor_interval=(0.1, 6.0)), p=0.5),
                    Augmentation(PillowColor(factor_interval=(0.0, 20.0)), p=0.3),
                ], p=0.8)
            ]

        # Initialize depth augmentations (following GigaPose & MegaPose)
        self.depth_augmentations = []
        if apply_depth_augmentation:
            if depth_augmentation_level == 0:
                # Original augmentations
                self.depth_augmentations += [
                    Augmentation(DepthBlurTransform(), p=0.3),
                    Augmentation(DepthEllipseDropoutTransform(), p=0.3),
                    Augmentation(DepthGaussianNoiseTransform(std_dev=0.01), p=0.3),
                    Augmentation(DepthMissingTransform(max_missing_fraction=0.2), p=0.3),
                ]
            elif depth_augmentation_level in {1, 2}:
                # Medium augmentation
                self.depth_augmentations += [
                    Augmentation(DepthBlurTransform(), p=0.3),
                    Augmentation(
                        DepthCorrelatedGaussianNoiseTransform(
                            gp_rescale_factor_min=15.0,
                            gp_rescale_factor_max=40.0,
                            std_dev=0.01,
                        ),
                        p=0.3,
                    ),
                    Augmentation(
                        DepthEllipseDropoutTransform(
                            ellipse_dropout_mean=175.0,
                            ellipse_gamma_shape=5.0,
                            ellipse_gamma_scale=2.0,
                        ),
                        p=0.5,
                    ),
                    Augmentation(
                        DepthEllipseNoiseTransform(
                            ellipse_dropout_mean=175.0,
                            ellipse_gamma_shape=5.0,
                            ellipse_gamma_scale=2.0,
                            std_dev=0.01,
                        ),
                        p=0.5,
                    ),
                    Augmentation(DepthGaussianNoiseTransform(std_dev=0.01), p=0.1),
                    Augmentation(DepthMissingTransform(max_missing_fraction=0.9), p=0.3),
                ]
                # Wrap all in a single augmentation with p=0.8
                self.depth_augmentations = [
                    Augmentation(self.depth_augmentations, p=0.8)
                ]
            else:
                raise ValueError(f"Unknown depth augmentation level {depth_augmentation_level}")
        
        # Get list of available tar shards
        all_tar_files = sorted([str(f) for f in self.webdataset_dir.glob("shard-*.tar")])
        
        # Filter by shard_ids if specified
        if shard_ids is not None:
            self.tar_files = [all_tar_files[i] for i in shard_ids if i < len(all_tar_files)]
            print(f"[{self.split_name}] Using {len(self.tar_files)}/{len(all_tar_files)} tar shards")
        else:
            self.tar_files = all_tar_files
            print(f"[{self.split_name}] Found {len(self.tar_files)} tar shards")
    
    # NOTE: This function is replaced by _parse_wds_sample
    def _load_scene_from_tar(self, tar: tarfile.TarFile, key: str) -> Optional[Dict]:
        """Load a scene from an open tar file."""
        try:
            sample = {}
            
            # Load files from tar
            for ext in self.tar_file_extensions:
                try:
                    tar_file = tar.extractfile(f"{key}.{ext}")
                    if tar_file is not None:
                        sample[ext] = tar_file.read()
                except KeyError:
                    print(f"Warning: Missing file {key}.{ext}")
                    pass
            
            if 'rgb.jpg' not in sample or 'camera.json' not in sample:
                return None

            # Load camera data
            camera_data = json.loads(sample['camera.json'])
            camera_K = np.array(camera_data['cam_K']).reshape(3, 3)
            # NOTE: MegaPose/BOP stores translations in millimeters. We use meters in our internal calculations
            camera_R_w2c = np.array(camera_data['cam_R_w2c']).reshape(3, 3)
            camera_t_w2c = np.array(camera_data['cam_t_w2c']) / 1000.0  # Convert mm to meters           
            
            # Parse scene data
            rgb = np.array(imageio.imread(io.BytesIO(sample['rgb.jpg'])))
            
            depth = None
            if 'depth.png' in sample:
                depth = imageio.imread(io.BytesIO(sample['depth.png']))
                depth = np.asarray(depth, dtype=np.float32) / 1000.0  # Convert mm to meters
                # Load depth scale (can vary per scene, e.g., 0.1, 1.0)
                camera_depth_scale = camera_data.get('depth_scale', 1.0)
                depth *= camera_depth_scale
                        
            # Load object data
            object_datas = []
            masks_visib = {}
            if 'gt.json' in sample:
                objects_gt = json.loads(sample['gt.json'])
                objects_gt_info = json.loads(sample['gt_info.json'])
                
                for idx, (gt, gt_info) in enumerate(zip(objects_gt, objects_gt_info)):
                    # Skip if object is not visible enough
                    if gt_info['visib_fract'] <= self.min_visib_fract:
                        continue
                    
                    object_datas.append({
                        'obj_id': gt['obj_id'],
                        'cam_R_m2c': np.array(gt['cam_R_m2c']).reshape(3, 3),
                        'cam_t_m2c': np.array(gt['cam_t_m2c']) / 1000.0, # Convert mm to meters
                        'bbox_visib': gt_info['bbox_visib'],
                        'bbox_obj': gt_info['bbox_obj'],
                        'visib_fract': gt_info['visib_fract'],
                        'instance_idx': idx,
                    })
                
                # Load visible masks
                if pycoco_utils is not None and 'mask_visib.json' in sample:
                    masks_visib_rle = json.loads(sample['mask_visib.json'])
                    masks_visib = {
                        k: pycoco_utils.rle_to_binary_mask(v) 
                        for k, v in masks_visib_rle.items()
                    }
            
            return {
                'rgb': rgb,
                'depth': depth,
                'camera_K': camera_K,
                'camera_R_w2c': camera_R_w2c,
                'camera_t_w2c': camera_t_w2c,
                'camera_depth_scale': camera_depth_scale,
                'object_datas': object_datas,
                'masks_visib': masks_visib,
                'key': key,
            }
        except Exception as e:
            print(f"Warning: Failed to load scene {key}: {e}")
            return None

    def _parse_wds_sample(self, sample: Dict[str, Union[bytes, str]]) -> Optional[Dict]:
        """Parse a webdataset sample dict into scene data.

        The webdataset pipeline provides a dict with keys like
        ``'rgb.jpg'``, ``'camera.json'``, ``'gt.json'``, etc. whose
        values are raw bytes.  This method applies the same parsing
        logic as :meth:`_load_scene_from_tar` (including mm → m
        conversions), but reads from the dict values directly instead
        of calling ``tar.extractfile()``.

        Returns:
            Parsed scene dict identical in structure to
            ``_load_scene_from_tar`` output, or ``None`` on failure.
        """
        key = sample.get('__key__', '?')
        try:
            if 'rgb.jpg' not in sample or 'camera.json' not in sample:
                return None

            # Load camera data
            camera_data = json.loads(sample['camera.json'])
            camera_K = np.array(camera_data['cam_K']).reshape(3, 3)
            # NOTE: MegaPose/BOP stores translations in millimeters.
            # We use meters in our internal calculations.
            camera_R_w2c = np.array(camera_data['cam_R_w2c']).reshape(3, 3)
            camera_t_w2c = np.array(camera_data['cam_t_w2c']) / 1000.0  # mm → m

            # Parse scene data
            rgb = np.array(imageio.imread(io.BytesIO(sample['rgb.jpg'])))

            depth = None
            camera_depth_scale = camera_data.get('depth_scale', 1.0)
            if 'depth.png' in sample:
                depth = imageio.imread(io.BytesIO(sample['depth.png']))
                depth = np.asarray(depth, dtype=np.float32) / 1000.0  # mm → m
                # Load depth scale (can vary per scene, e.g., 0.1, 1.0)
                depth *= camera_depth_scale

            # Load object data
            object_datas = []
            masks_visib = {}
            if 'gt.json' in sample:
                objects_gt = json.loads(sample['gt.json'])
                objects_gt_info = json.loads(sample['gt_info.json'])

                for idx, (gt, gt_info) in enumerate(zip(objects_gt, objects_gt_info)):
                    # Skip if object is not visible enough
                    if gt_info['visib_fract'] <= self.min_visib_fract:
                        continue

                    object_datas.append({
                        'obj_id': gt['obj_id'],
                        'cam_R_m2c': np.array(gt['cam_R_m2c']).reshape(3, 3),
                        'cam_t_m2c': np.array(gt['cam_t_m2c']) / 1000.0,  # mm → m
                        'bbox_visib': gt_info['bbox_visib'],
                        'bbox_obj': gt_info['bbox_obj'],
                        'visib_fract': gt_info['visib_fract'],
                        'instance_idx': idx,
                    })

                # Load visible masks
                if pycoco_utils is not None and 'mask_visib.json' in sample:
                    masks_visib_rle = json.loads(sample['mask_visib.json'])
                    masks_visib = {
                        k: pycoco_utils.rle_to_binary_mask(v)
                        for k, v in masks_visib_rle.items()
                    }

            return {
                'rgb': rgb,
                'depth': depth,
                'camera_K': camera_K,
                'camera_R_w2c': camera_R_w2c,
                'camera_t_w2c': camera_t_w2c,
                'camera_depth_scale': camera_depth_scale,
                'object_datas': object_datas,
                'masks_visib': masks_visib,
                'key': key,
            }
        except Exception as e:
            print(f"Warning: Failed to parse wds sample {key}: {e}")
            return None
    
    
    def _find_nearest_template(self, R_cam_obj: np.ndarray) -> int:
        """
        Find nearest template using OpenGL z-axis location (GigaPose approach).
        
        Both query and templates are converted to OpenGL for comparison:
        - Query: OpenCV M2C -> convert to OpenGL M2C
        - Templates: OpenCV M2C -> convert to OpenGL M2C
        - Compare z-axis locations in OpenGL space
        """
        # Since our poses are in M2C convention, we should select the 3rd row for the forward vector in look-at matrices.
        # Convert query rotation from OpenCV M2C to OpenGL M2C
        query_opengl_R = convert_camera_convention(R_cam_obj, is_c2w=False)
        query_location = query_opengl_R[2, :3]  # Z-axis direction
             
        # Find nearest template by z-axis location in OpenGL space
        distances = np.linalg.norm(
            query_location - self._template_opengl_locations, 
            axis=1
        )
        # Select the nearest template
        view_id = np.argmin(distances)

        # # Select the template from the nearest k views randomly
        # topk_indices = np.argpartition(distances, k)[:k]
        # view_id = np.random.choice(topk_indices)

        return int(view_id)
    
    def _load_template(self, object_id: int, template_idx: int) -> Dict:
        """Load raw template (before CropResizePad)."""
        model_dir = self.template_dir / f"obj_{object_id:06d}"
        
        # Load RGB
        rgb_path = model_dir / "rgb" / f"{template_idx:04d}.png"
        rgb = cv2.imread(str(rgb_path))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        
        # Load depth
        depth_path = model_dir / "depth" / f"{template_idx:04d}.png"
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        depth = depth / 1000.0  # Convert to meters
        
        # Load mask
        mask_path = model_dir / "mask" / f"{template_idx:04d}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
        
        # Get bounding box from mask
        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            # Empty mask - use full image
            bbox = [0, 0, rgb.shape[1], rgb.shape[0]]
        else:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            bbox = [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]
        
        # Use pre-loaded template camera intrinsics (cached in __init__)
        template_K = self._template_K.copy()

        # Load pre-sampled surface points (object/model space, metres)
        pts_path = model_dir / "surface_points.npy"
        surface_points = np.load(str(pts_path))  # (N, 3) float32

        return {
            'rgb': rgb,
            'depth': depth, # Depth in meters
            'mask': mask,
            'bbox': bbox,
            'K': template_K,
            'camera_w2c': self.template_camera_w2c[template_idx],  # OpenCV W2C for correspondence
            'surface_points': surface_points,  # (N, 3) object-space, metres
        }

    def _get_cached_template(self, object_id: int, template_idx: int) -> Dict:
        """Load template with FIFO caching to reduce disk I/O.

        Cache key is (object_id, template_idx).  When the cache exceeds
        ``self._cache_size`` entries, the oldest entry is evicted.
        Set ``cache_size=0`` at init to disable caching.
        """
        key = (object_id, template_idx)
        cached = self._template_cache.get(key)
        if cached is not None:
            return cached

        template = self._load_template(object_id, template_idx)

        if self._cache_size > 0:
            self._template_cache[key] = template
            self._template_cache_keys.append(key)
            # FIFO eviction
            while len(self._template_cache_keys) > self._cache_size:
                oldest = self._template_cache_keys.popleft()
                self._template_cache.pop(oldest, None)

        return template
    
    
    def _create_sample(self, scene_data: Dict, obj_data: Dict) -> Dict:
        """Create a query-template pair from scene and object data."""
        # Get object info
        obj_id = obj_data['obj_id']
        
        # Get object pose from MegaPose
        R_cam_obj = obj_data['cam_R_m2c']
        t_cam_obj = obj_data['cam_t_m2c'] # Translation in meters (see _load_scene_from_tar)
        bbox = obj_data['bbox_visib']
        
        # Find nearest template
        template_idx = self._find_nearest_template(R_cam_obj)
        
        # Load template
        template_data = self._get_cached_template(obj_id, template_idx)
        
        # === Template Processing: CropResizePad ===
        template_rgb, template_M = crop_resize_pad(
            template_data['rgb'], template_data['bbox'], self.crop_size
        )        
        template_mask, _ = crop_resize_pad(
            template_data['mask'].astype(np.uint8), template_data['bbox'], self.crop_size
        )
        template_mask = template_mask > 0
        
        # === Query Processing: CropResizePad ===
        # Crop and resize query RGB (returns image and affine matrix M)
        query_rgb, query_M = crop_resize_pad(scene_data['rgb'], bbox, self.crop_size)
        
        # Store FULL depth (in meters)
        query_depth_full = scene_data['depth']  # Keep original resolution

        # Get query mask (cropped)
        query_mask = np.ones((self.crop_size, self.crop_size), dtype=bool)
        if str(obj_data['instance_idx']) in scene_data['masks_visib']:
            full_mask = scene_data['masks_visib'][str(obj_data['instance_idx'])]
            query_mask, _ = crop_resize_pad(full_mask.astype(np.uint8), bbox, self.crop_size)
            query_mask = query_mask > 0
        
        # Keep ORIGINAL camera intrinsics (don't adjust for crop!)
        # We'll use affine transform instead
        query_K = scene_data['camera_K'].copy()
        
        # Build camera W2C pose (from camera.json)
        query_camera_w2c = np.eye(4, dtype=np.float32)
        query_camera_w2c[:3, :3] = scene_data['camera_R_w2c']
        query_camera_w2c[:3, 3] = scene_data['camera_t_w2c']
        
        # Build object M2C pose (model-to-camera, from gt.json)
        # Use m2c convention as in MegaPose
        query_object_m2c = np.eye(4, dtype=np.float32)
        query_object_m2c[:3, :3] = R_cam_obj
        query_object_m2c[:3, 3] = t_cam_obj
        
        # Should we return these as tensor? 
        return {
            'query_rgb': query_rgb,
            'query_depth_full': query_depth_full,
            'query_mask': query_mask,
            'query_K': query_K,
            'query_M': query_M,
            # we may not being used query w2c
            'query_camera_w2c': query_camera_w2c,  # Camera world-to-camera (for correspondence)
            'query_object_m2c': query_object_m2c,  # Object model-to-camera (for GT pose)
            'camera_depth_scale': scene_data['camera_depth_scale'],  # Per-scene depth scale
            'template_rgb': template_rgb,
            'template_depth_full': template_data['depth'], # not used
            'template_mask': template_mask, # not used
            'template_K': template_data['K'], # not used
            'template_M': template_M, # not used
            'template_camera_w2c': template_data['camera_w2c'],  # Template camera W2C
            'surface_points': template_data['surface_points'],  # (N, 3) object-space, metres

            # Comment out only for visualization
            # 'template_idx': template_idx,
            # 'object_id': obj_id,
            # 'scene_id': scene_data['key'],
        }
    
    def _apply_augmentations(self, scene_data: Dict) -> Dict:
        """Apply RGB and depth augmentations to scene data."""
        rgb = scene_data['rgb']
        depth = scene_data['depth']
        
        # Apply RGB augmentations
        for aug in self.rgb_augmentations:
            rgb, depth = aug(rgb, depth)
        
        # Apply depth augmentations
        if depth is not None:
            for aug in self.depth_augmentations:
                rgb, depth = aug(rgb, depth)
        
        scene_data['rgb'] = rgb
        scene_data['depth'] = depth
        return scene_data
    
    def _filter_valid_objects(self, scene_data: Dict) -> List[Dict]:
        """
        Filter objects based on visibility, area, and other criteria.
        
        Criteria:
        1. Visibility fraction >= min_visib_fract (already filtered in _load_scene_from_tar)
        2. Bounding box area >= min_area (if specified)
        3. Valid bounding box (all coordinates >= 0)
        """
        valid_objects = []
        
        for obj_data in scene_data['object_datas']:
            valid = True
            
            # Check bounding box validity
            bbox = obj_data['bbox_visib']
            if not all(x >= 0 for x in bbox):
                valid = False
            
            # Check minimum area
            if valid and self.min_area is not None:
                area = bbox[2] * bbox[3]  # width * height
                if area < self.min_area:
                    valid = False
            
            if valid:
                valid_objects.append(obj_data)
        
        return valid_objects
    
    def __iter__(self) -> Iterator[Dict]:
        """Infinite iterator over object samples using webdataset streaming.

        Uses ``wds.ResampledShards`` for infinite shard-level resampling
        with built-in shuffling (following MegaPose approach), and
        ``wds.shuffle`` for sample-level buffered shuffling.

        Each yield is a single processed (query, template) sample dict
        ready for the collate function.
        """
        pipeline = wds.DataPipeline(
            wds.ResampledShards(self.tar_files),     # infinite, shuffled shards
            tarfile_to_samples(),                     # stream tar → grouped sample dicts
            wds.shuffle(self.shuffle_buffer_size),    # sample-level shuffle buffer
        )

        for wds_sample in pipeline:
            scene_data = self._parse_wds_sample(wds_sample)
            if scene_data is None:
                continue

            # Apply augmentations before object selection
            scene_data = self._apply_augmentations(scene_data)
            objects = scene_data['object_datas']

            if not objects:
                continue

            # Sample up to max_objects_per_image objects from the image
            sampled_objects = random.sample(
                objects, min(len(objects), self.max_objects_per_image)
            )

            for obj_data in sampled_objects:
                try:
                    sample = self._create_sample(scene_data, obj_data)
                    yield sample
                except Exception as e:
                    print(
                        f"Warning: Failed to create sample for "
                        f"{scene_data['key']}, obj {obj_data['obj_id']}: {e}"
                    )
                    continue


def megapose_collate_fn(
    batch: List[Dict],
    crop_size: int = 224,
    patch_size: int = 16,
    apply_jitter_augmentation: bool = False,
    jitter_sigma_px: float = 4.0,
    jitter_fraction: float = 0.4,
    calc_gt_corres: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for MegaPose dataset to perform correspondence computation in batches for faster computation. 

    Args:
        batch: List of sample dicts from MegaPoseSceneDataset.
        crop_size: Crop size used during preprocessing (default: 224).
        patch_size: DINO patch size (default: 16).
        apply_jitter_augmentation: Whether to apply jitter augmentation to the GT 2D template correspondences.
        jitter_sigma_px: Standard deviation of zero-mean Gaussian noise.
        jitter_fraction: Fraction of visible patches to corrupt per sample.
        calc_gt_corres: Whether to compute GT correspondences.
        
    Returns RGB images and 3D points (computed with correct coordinate frames).
    Feature extraction happens in PosePipeline.forward_training().
    """
    # Stack tensors
    query_rgb = torch.from_numpy(np.stack([b['query_rgb'] for b in batch]))
    query_depth_full = torch.from_numpy(np.stack([b['query_depth_full'] for b in batch]))
    query_mask = torch.from_numpy(np.stack([b['query_mask'] for b in batch]))
    query_K = torch.from_numpy(np.stack([b['query_K'] for b in batch]))
    query_M = torch.from_numpy(np.stack([b['query_M'] for b in batch]))

    template_rgb = torch.from_numpy(np.stack([b['template_rgb'] for b in batch]))
    template_depth_full = torch.from_numpy(np.stack([b['template_depth_full'] for b in batch]))
    template_mask = torch.from_numpy(np.stack([b['template_mask'] for b in batch]))
    template_K = torch.from_numpy(np.stack([b['template_K'] for b in batch]))
    template_M = torch.from_numpy(np.stack([b['template_M'] for b in batch]))

    query_camera_w2c = torch.from_numpy(np.stack([b['query_camera_w2c'] for b in batch])).float()
    template_camera_w2c = torch.from_numpy(np.stack([b['template_camera_w2c'] for b in batch])).float()
    query_object_m2c = torch.from_numpy(np.stack([b['query_object_m2c'] for b in batch])).float()

    # Compute GT correspondences
    if calc_gt_corres:
        gt_patch_idx, gt_2d_in_template, gt_3d_in_template = compute_correspondences(
            query_depth_full=query_depth_full,
            query_K=query_K,
            query_M=query_M,
            query_mask_cropped=query_mask,
            query_camera_w2c=query_camera_w2c,
            query_object_m2c=query_object_m2c,
            template_depth_full=template_depth_full,
            template_K=template_K,
            template_M=template_M,
            template_mask_cropped=template_mask,
            template_camera_w2c=template_camera_w2c,
            crop_size=crop_size,
            patch_size=patch_size,
            depth_threshold=0.3,
            mask_sampling_threshold=0.25,
        ) # (B, P), (B, P, 2), (B, P, 3)

        # Visibility mask: True where a valid match exists (not the no-match class)
        P = gt_patch_idx.shape[-1] # num of patches = no-match class index
        vis_mask = (gt_patch_idx != P)  # (B, P) bool

        # Template patch centers in crop space
        template_patch_centers = compute_patch_centers(crop_size, patch_size)  # (P, 2)

        # For each query patch, get the center of its matched template patch
        # gt_patch_idx = torch.argmax(patch_cls_probs, dim=-1)  # (B, P)
        # Clamp index for safe gather (no-match patches get a dummy center, masked later)
        # P = gt_patch_idx.shape[-1] # num of patches = no-match class index
        clamped_idx = gt_patch_idx.clamp(max=P - 1)  # (B, P)
        matched_centers = template_patch_centers[clamped_idx]  # (B, P, 2)

        # GT offset: fractional displacement from matched patch center, in patch units
        # gt_2d_in_template is already in crop space (from compute_correspondences)
        gt_offset = (gt_2d_in_template - matched_centers) / patch_size  # (B, P, 2)
        # Set the offset to 0 for the invisible patches
        gt_offset[gt_patch_idx == P] = 0.0
    else:
        gt_patch_idx, gt_2d_in_template, gt_3d_in_template, gt_offset, vis_mask = None, None, None, None, None


    # Stack surface points (object-space, metres) — used for DisentangledPointMatchingLoss
    surface_points = torch.from_numpy(
        np.stack([b['surface_points'] for b in batch])
    ).float()  # (B, N, 3)

    # Normalize inputs to [0, 1]
    query_rgb_chw = query_rgb.permute(0, 3, 1, 2).float().div(255.0)
    template_rgb_chw = template_rgb.permute(0, 3, 1, 2).float().div(255.0)

    return {
        # [0, 1] float32 CHW tensors
        'query_rgb': query_rgb_chw,              # (B, 3, H, W)
        'template_rgb': template_rgb_chw,        # (B, 3, H, W)

        # Query camera data
        'query_K': query_K,                      # (B, 3, 3) camera intrinsics
        'query_M': query_M,                      # (B, 3, 3) affine full -> crop

        # Template data for 2D→3D depth lookup
        'template_depth_full': template_depth_full,  # (B, H, W) rendered depth in metres
        'template_K': template_K,                    # (B, 3, 3) template intrinsics (full-image space)
        'template_M': template_M,                    # (B, 3, 3) affine full -> crop (for template)

        # Template camera pose for final pose composition
        # TODO: This is not necessary, we can supervise on relative pose (template to camera)
        'template_camera_w2c': template_camera_w2c,  # (B, 4, 4) Template camera W2C (= M2C)

        # GT labels for cross-entropy classification
        'gt_patch_idx': gt_patch_idx,            # (B, P) int64, values in [0, P] where P = no-match

        # Soft GT
        # 'patch_cls_probs': patch_cls_probs,      # (B, P, P+1) soft distribution

        # GT offset targets for regression head (crop space, patch-normalized)
        'gt_offset': gt_offset,                  # (B, P, 2) float, [-0.5, 0.5]

        # Visibility mask: True where valid match exists (Not used currently, calculated on-the-fly based on the predicted patch classification scores) 
        'vis_mask': vis_mask,                    # (B, P) bool

        # GT 3D in template cam (used for PnP pretrain mode)
        'gt_3d_pts_in_template': gt_3d_in_template,  # (B, P, 3)

        # GT pose for pose loss
        'gt_pose': query_object_m2c,             # (B, 4, 4)

        # Object surface points in model space — used by DisentangledPointMatchingLoss
        'surface_points': surface_points,        # (B, N, 3) object-space, metres

        # Metadata
        # Comment-out for their usage in visualization scripts
        #'scene_id': [b['scene_id'] for b in batch],
        #'object_id': [b['object_id'] for b in batch],
        #'template_idx': [b['template_idx'] for b in batch],
    }



