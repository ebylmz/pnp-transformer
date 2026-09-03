import os
import numpy as np
import trimesh
import pyrender
from typing import Dict, Tuple

from pnp_transformer.utils.transforms import invert_transform_matrix
from pnp_transformer.data.camera import CameraIntrinsics

class ObjectRenderer:
    """
    Object renderer for generating object templates.
    """
    
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        device: str = "cuda"
    ):
        """
        Initialize the renderer.
        
        Args:
            width: Image width (default: 640)
            height: Image height (default: 480)
            device: Device to use for rendering
        """
        self.width = width
        self.height = height
        self.device = device
        
        # Initialize renderer (created on first use)
        self.renderer = None
        self.im_size = None

            
    def create_scene(
        self, 
        mesh: trimesh.Trimesh,
        camera_intrinsics: CameraIntrinsics
    ) -> Tuple[pyrender.Scene, pyrender.Node, pyrender.Node]:
        """
        Create a scene with the mesh, camera, and light.
        
        This should be called once per model. The returned camera and light nodes
        can have their poses updated for different viewpoints.
        
        Args:
            mesh: Object mesh to add to scene
            camera_intrinsics: Camera intrinsics for creating the camera
            
        Returns:
            Tuple of (scene, camera_node, light_node)
        """
        # Initialize renderer if needed (must be done before creating scene)
        if self.renderer is None or self.im_size != (camera_intrinsics.width, camera_intrinsics.height):
            self.im_size = (camera_intrinsics.width, camera_intrinsics.height)
            self.renderer = pyrender.OffscreenRenderer(
                camera_intrinsics.width,
                camera_intrinsics.height
            )
        
        # Create scene
        # ambient_light = np.array([0.02, 0.02, 0.02, 1.0])
        ambient_light = np.array([0.1, 0.1, 0.1, 1.0])
        scene = pyrender.Scene(
            bg_color=np.zeros(4),
            ambient_light=ambient_light
        )
        
        # Add mesh to scene at origin
        pyrender_mesh = pyrender.Mesh.from_trimesh(mesh)
        scene.add(pyrender_mesh, pose=np.eye(4))
        
        # Create and add camera (pose will be updated per viewpoint)
        camera = pyrender.IntrinsicsCamera(
            fx=camera_intrinsics.fx,
            fy=camera_intrinsics.fy,
            cx=camera_intrinsics.cx,
            cy=camera_intrinsics.cy,
            znear=0.1,
            zfar=10.0
        )
        camera_node = scene.add(camera, pose=np.eye(4))
        
        # Create and add light (pose will be updated per viewpoint)
        # light = pyrender.SpotLight(
        #     color=np.ones(3),
        #     intensity=6.0,
        #     innerConeAngle=np.pi / 16.0,
        #     outerConeAngle=np.pi / 6.0,
        # )
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=4.0)
        
        light_node = scene.add(light, pose=np.eye(4))
        
        return scene, camera_node, light_node

    def render_template(
        self,
        camera_pose: np.ndarray,
        scene: pyrender.Scene,
        camera_node: pyrender.Node,
        light_node: pyrender.Node,
        object_zoom: float
    ) -> Dict[str, np.ndarray]:
        """
        Render a template image by updating camera and light poses.
        
        Args:
            camera_pose: Camera pose matrix in OpenGL coordinates (C2W)
            scene: Pre-created scene with mesh, camera, and light
            camera_node: Camera node whose pose will be updated
            light_node: Light node whose pose will be updated
            object_zoom: Zoom factor for object (1.0 = no zoom)
            
        Returns:
            Dictionary containing rendered images (rgb, depth, mask)
        """
        # Light shouldn't be too close to the object (causes artifacts)
        # light_pose = camera_pose.copy()
        # light_pose[:3, 3] /= object_zoom # Undo the zoom
        
        scene.set_pose(camera_node, pose=camera_pose)
        scene.set_pose(light_node, pose=camera_pose)
        
        # Render
        color, depth = self.renderer.render(scene)
        
        # Create mask
        mask = (depth > 0).astype(np.uint8) * 255
        
        # Convert RGB from [0, 255] to [0.0, 1.0]
        color = color.astype(np.float32) / 255.0
        
        # Convert depth to millimeters
        depth = depth * 1000.0
        
        return {
            'rgb': color,
            'depth': depth,
            'mask': mask
        }
    
    def reset_renderer(self) -> None:
        """
        Reset the offscreen renderer to free OpenGL resources.
        
        This should be called periodically (e.g., every 10-20 models) to prevent
        memory accumulation in the OpenGL context.
        """
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None
            self.im_size = None