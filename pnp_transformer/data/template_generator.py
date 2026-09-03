"""
Template generation for offline onboarding.

This module generates template images (RGB, mask, depth) from multiple viewpoints
of 3D models for offline feature extraction.
"""

import os
import json
from typing import Dict, List, Any, Optional
import numpy as np
import cv2
import trimesh

from pnp_transformer.utils.rendering import ObjectRenderer
from pnp_transformer.data.camera import CameraIntrinsics
from pnp_transformer.utils.transforms import invert_transform_matrix
from pnp_transformer.utils.data_utils import load_mesh, sample_surface_points
from pnp_transformer.utils.icosphere import sample_viewpoints


class TemplateGenerator:
    """
    Template generator for offline model onboarding.
    
    Generates template images from multiple viewpoints of 3D models.
    """
    
    def __init__(
        self,
        output_dir: str = "onboarding",
        width: int = 640,
        height: int = 480,
        num_subdiv: int = 0,
        zoom: float = 0.4,
        device: str = "cuda",
        n_surface_points: int = 1024,
    ):
        """
        Initialize template generator.
        
        Args:
            output_dir: Base directory for saving templates
            width: Image width (default: 640)
            height: Image height (default: 480)
            num_subdiv: Icosphere subdivision level (0: 42, 1: 162, 2: 642 templates)
            zoom: Camera zoom factor (0.4 for GSO, 1.0 for BOP)
            device: Device to use for rendering
            n_surface_points: Number of surface points to sample per model (default: 1024)
        """
        self.output_dir = output_dir
        self.width = width
        self.height = height
        self.num_subdiv = num_subdiv
        self.zoom = zoom
        self.device = device
        self.n_surface_points = n_surface_points
        
        # Fixed camera intrinsics (640x480)
        self.camera_intrinsics = CameraIntrinsics(
            fx=572.4114,
            fy=573.57043,
            cx=320.0,
            cy=240.0,
            width=width,
            height=height
        )
        print(f"Using fixed camera intrinsics: {width}x{height}, fx={self.camera_intrinsics.fx:.2f}, fy={self.camera_intrinsics.fy:.2f}")
        
        # Initialize renderer
        self.renderer = ObjectRenderer(
            width=width,
            height=height,
            device=device
        )
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Sample viewpoints once and reuse for all objects
        print(f"Sampling viewpoints (subdivision level {num_subdiv})...")
        # Viewpoints are generated as camera-to-world (c2w) transforms in OpenGL convention
        self.viewpoint_samples = sample_viewpoints(n_subdiv=num_subdiv)
        print(f"Generated {len(self.viewpoint_samples)} viewpoints")
        
        # Save template poses as OpenCV w2c (which is same as m2c since the object is at the center of the world)
        # Apply zoom to adjust camera distance from object
        template_poses_c2m = np.array([sample['pose_cv'] for sample in self.viewpoint_samples])
        # TODO: Do we need a zoom parameter? We can adjust the camera distance in the renderer directly.
        template_poses_c2m[:, :3, 3] *= zoom  # Apply zoom factor
        
        # Convert c2m to m2c for storage
        # We use c2m for pyrender (in opengl convention) and m2c for other uses following the BOP convention.
        template_poses_m2c = np.array([invert_transform_matrix(pose) for pose in template_poses_c2m])
        
        poses_path = os.path.join(output_dir, "template_poses.npy") # TODO: would be nice to save as "template_poses_c2m_opencv.npy"
        np.save(poses_path, template_poses_m2c)
        print(f"Saved {len(template_poses_m2c)} template poses as m2c (OpenCV) to {poses_path}")
        
        # Save camera configuration globally (shared across all objects)
        camera_config = {
            'fx': float(self.camera_intrinsics.fx),
            'fy': float(self.camera_intrinsics.fy),
            'cx': float(self.camera_intrinsics.cx),
            'cy': float(self.camera_intrinsics.cy),
            'width': int(self.camera_intrinsics.width),
            'height': int(self.camera_intrinsics.height),
            'zoom': float(zoom)
        }
        camera_config_path = os.path.join(output_dir, "camera_config.json")
        with open(camera_config_path, 'w') as f:
            json.dump(camera_config, f, indent=2)
        print(f"Saved camera config to {camera_config_path}")
        
        # Also update viewpoint_samples for rendering (both OpenCV and OpenGL poses)
        for sample in self.viewpoint_samples:
            sample['pose_cv'][:3, 3] *= zoom
            sample['pose_gl'][:3, 3] *= zoom
            
        # Save renderer config
        renderer_config = {
            'width': width,
            'height': height,
            'num_subdiv': num_subdiv,
            'num_templates': len(self.viewpoint_samples),
            'convention': 'opencv',  # Pose convention used in template_poses.npy
            'camera_intrinsics': {
                'fx': self.camera_intrinsics.fx,
                'fy': self.camera_intrinsics.fy,
                'cx': self.camera_intrinsics.cx,
                'cy': self.camera_intrinsics.cy
            }
        }
        
        config_path = os.path.join(output_dir, "renderer_config.json")
        with open(config_path, 'w') as f:
            json.dump(renderer_config, f, indent=2)
        print(f"Saved renderer config to {config_path}")
    
    def generate_templates_for_model(
        self,
        model_path: str,
        object_id: int,
        mesh_units: str = "m",
        scaling_factor: float = 1.0,
        models_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate templates for a single model and save them to organized directories.
        
        Args:
            model_path: Path to 3D model file
            object_id: Object ID (e.g., 1, 6, 8)
            mesh_units: Units of mesh vertices ('m' or 'mm')
            scaling_factor: Additional scaling factor after unit conversion
            models_info: Model information dictionary
            
        Returns:
            Dictionary containing generation results and metadata
        """
        #print(f"Generating templates for object {object_id:02d}...")
        
        # Create model-specific directory structure
        model_dir = os.path.join(self.output_dir, f"obj_{object_id:06d}")
        rgb_dir = os.path.join(model_dir, "rgb")
        mask_dir = os.path.join(model_dir, "mask")
        depth_dir = os.path.join(model_dir, "depth")
        
        for dir_path in [rgb_dir, mask_dir, depth_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Load mesh with proper unit conversion and scaling
        mesh = load_mesh(model_path, mesh_units=mesh_units, scaling_factor=scaling_factor)
        #print(f"  Mesh extents: {mesh.extents}")
        
        # Use pre-sampled viewpoints
        viewpoint_samples = self.viewpoint_samples
        
        #print(f"Rendering {len(viewpoint_samples)} templates for object {object_id:02d}...")
        
        # Create scene once with mesh, camera, and light nodes
        scene, camera_node, light_node = self.renderer.create_scene(mesh, self.camera_intrinsics)
        
        # Render templates by updating camera/light poses
        templates = []
        for sample in viewpoint_samples:
            # PyRender uses OpenGL convention (C2W)
            pose_gl = sample['pose_gl']
            
            # Render template by updating node poses
            template_render = self.renderer.render_template(
                pose_gl, scene, camera_node, light_node, self.zoom
            )
            
            templates.append({
                'rgb': template_render['rgb'],
                'depth': template_render['depth'],
                'mask': template_render['mask'],
                'camera_pose': sample['pose_cv'],
            })
        
        #print(f"Rendered {len(templates)} templates for object {object_id:02d}")

        
        # Save templates to organized directories
        
        for i, template in enumerate(templates):
            # Extract template data
            rgb = template['rgb']  # (H, W, 3) in range [0, 1]
            depth = template['depth']  # (H, W) in millimeters
            mask = template['mask']  # (H, W) in range [0, 255]
            camera_pose = template['camera_pose']
            
            # Convert RGB to uint8 for saving
            rgb_uint8 = (rgb * 255).astype(np.uint8)
            
            # Save RGB image
            rgb_filename = f"{i:04d}.png"
            rgb_path = os.path.join(rgb_dir, rgb_filename)
            cv2.imwrite(rgb_path, cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))
            
            # Save depth image (keep in millimeters for consistency)
            depth_filename = f"{i:04d}.png"
            depth_path = os.path.join(depth_dir, depth_filename)
            # Convert depth to uint16 for PNG storage (millimeters)
            depth_uint16 = depth.astype(np.uint16)
            cv2.imwrite(depth_path, depth_uint16)
            
            # Save mask image
            mask_filename = f"{i:04d}.png"
            mask_path = os.path.join(mask_dir, mask_filename)
            cv2.imwrite(mask_path, mask)
        
        #print(f"Saved templates for object {object_id:02d} to {model_dir}")
        #print(f"  - RGB images: {rgb_dir}")
        #print(f"  - Depth images: {depth_dir}")
        #print(f"  - Mask images: {mask_dir}")
        
        # Sample surface points from the mesh and persist them
        # Points are in object/model space (same units as the mesh, i.e. metres)
        surface_pts = sample_surface_points(mesh, n_points=self.n_surface_points)
        pts_path = os.path.join(model_dir, "surface_points.npy")
        np.save(pts_path, surface_pts)

        if models_info is not None:
            obj_key = str(object_id)
            if obj_key in models_info and "diameter" in models_info[obj_key]:
                diameter_mm = float(models_info[obj_key]["diameter"])
                model_info = {
                    "object_id": object_id,
                    "diameter_mm": diameter_mm,
                    "diameter_m": diameter_mm / 1000.0,
                }
                with open(os.path.join(model_dir, "model_info.json"), "w") as f:
                    json.dump(model_info, f, indent=2)

        # Clean up to prevent memory accumulation
        del mesh
        del templates
        
        # Force garbage collection to free memory immediately
        import gc
        gc.collect()
        
        return {
            'object_id': object_id,
            'model_dir': model_dir,
            'num_templates': len(viewpoint_samples),
        }

    def load_camera_config(self, object_id: int) -> Dict[str, Any]:
        """
        Load camera configuration for a specific model.
        
        Args:
            object_id: Object identifier (e.g., 1, 6)
            
        Returns:
            Dictionary containing camera intrinsics
        """
        model_dir = os.path.join(self.output_dir, f"obj_{object_id:06d}")
        config_path = os.path.join(model_dir, "camera_config.json")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Camera config not found: {config_path}")
        
        with open(config_path, 'r') as f:
            return json.load(f)
