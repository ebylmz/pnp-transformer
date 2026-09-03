import torch
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Union
import trimesh
import open3d as o3d
from scipy.spatial.transform import Rotation
import pyrender
import PIL.Image


class CameraIntrinsics:
    """
    This class manages camera intrinsic parameters and provides utilities for camera-related operations.
    """
    
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        depth_scale: float = 1.0
    ):
        """
        Initialize camera intrinsics.
        
        Args:
            fx: Focal length in x direction
            fy: Focal length in y direction
            cx: Principal point x coordinate
            cy: Principal point y coordinate
            width: Image width
            height: Image height
            depth_scale: Depth scale factor (multiply depth image with this to get depth in mm)
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.depth_scale = depth_scale
        
        # Create intrinsic matrix
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
    def to_matrix(self) -> np.ndarray:
        """
        Get camera intrinsic matrix.
        
        Returns:
            Camera intrinsic matrix (3, 3)
        """
        return self.K.copy()
    
    def to_tensor(self, device: str = "cuda") -> torch.Tensor:
        """
        Convert to PyTorch tensor.
        
        Args:
            device: Device to place tensor on
            
        Returns:
            Camera intrinsic matrix tensor (3, 3)
        """
        return torch.tensor(self.K, dtype=torch.float32, device=device)
    
    def project_points(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D points to 2D image coordinates.
        
        Args:
            points_3d: 3D points (N, 3)
            
        Returns:
            Projected 2D coordinates (N, 2)
        """
        # Project to image plane
        projected = (self.K @ points_3d.T).T
        projected_2d = projected[:, :2] / projected[:, 2:3]
        
        return projected_2d
    
    def unproject_points(self, points_2d: np.ndarray, depths: np.ndarray) -> np.ndarray:
        """
        Unproject 2D points to 3D coordinates.
        
        Args:
            points_2d: 2D points (N, 2)
            depths: Depth values (N,)
            
        Returns:
            Unprojected 3D coordinates (N, 3)
        """
        x = (points_2d[:, 0] - self.cx) * depths / self.fx
        y = (points_2d[:, 1] - self.cy) * depths / self.fy
        z = depths
        
        return np.stack([x, y, z], axis=1)
    
    def is_point_visible(self, point_3d: np.ndarray) -> bool:
        """
        Check if a 3D point is visible in the camera view.
        
        Args:
            point_3d: 3D point (3,)
            
        Returns:
            True if point is visible
        """
        # Project point
        projected = self.project_points(point_3d.reshape(1, 3))[0]
        
        # Check if point is within image bounds and in front of camera
        return (0 <= projected[0] < self.width and 
                0 <= projected[1] < self.height and 
                point_3d[2] > 0)
    
    def adjust_for_patch_size(self, patch_size: int) -> 'CameraIntrinsics':
        """
        Create a new CameraIntrinsics with dimensions adjusted to be divisible by patch size.
        
        This is useful for ensuring DINOv2 compatibility when rendering 3D models.
        
        Args:
            patch_size: DINOv2 patch size (e.g., 14 for ViT-B/14)
            
        Returns:
            New CameraIntrinsics with adjusted dimensions
        """
        # Calculate new dimensions that are divisible by patch size
        new_width = (self.width // patch_size) * patch_size
        new_height = (self.height // patch_size) * patch_size
        
        # Adjust principal point proportionally
        scale_x = new_width / self.width
        scale_y = new_height / self.height
        
        new_cx = self.cx * scale_x
        new_cy = self.cy * scale_y
        new_fx = self.fx * scale_x
        new_fy = self.fy * scale_y
        
        return CameraIntrinsics(
            fx=new_fx,
            fy=new_fy,
            cx=new_cx,
            cy=new_cy,
            width=new_width,
            height=new_height
        )
    
    @classmethod
    def from_dict(cls, intrinsics_dict: Dict) -> 'CameraIntrinsics':
        """
        Create camera intrinsics from dictionary.
        
        Args:
            intrinsics_dict: Dictionary containing camera parameters
            
        Returns:
            CameraIntrinsics instance
        """
        return cls(
            fx=intrinsics_dict['fx'],
            fy=intrinsics_dict['fy'],
            cx=intrinsics_dict['cx'],
            cy=intrinsics_dict['cy'],
            width=intrinsics_dict['width'],
            height=intrinsics_dict['height']
        )
    
    @classmethod
    def from_matrix(cls, K: np.ndarray, width: int, height: int) -> 'CameraIntrinsics':
        """
        Create camera intrinsics from matrix.
        
        Args:
            K: Camera intrinsic matrix (3, 3)
            width: Image width
            height: Image height
            
        Returns:
            CameraIntrinsics instance
        """
        return cls(
            fx=K[0, 0],
            fy=K[1, 1],
            cx=K[0, 2],
            cy=K[1, 2],
            width=width,
            height=height
        )

    @classmethod
    def from_bop_dict(cls, bop_dict: dict, width: int, height: int) -> 'CameraIntrinsics':
        """
        Create CameraIntrinsics from a BOP benchmark-style dictionary.
        Args:
            bop_dict: Dictionary with 'cam_K' (flat 3x3 list) and optionally 'depth_scale'
            width: Image width
            height: Image height
        Returns:
            CameraIntrinsics instance
        """
        K = np.array(bop_dict['cam_K'], dtype=np.float32).reshape(3, 3)
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        
        # Extract depth_scale if present, default to 1.0
        depth_scale = bop_dict.get('depth_scale', 1.0)
        
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height, depth_scale=depth_scale)
