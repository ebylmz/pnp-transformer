import bpy
import bmesh
import math
import numpy as np
from typing import List, Dict, Any, Tuple

from pnp_transformer.utils.transforms import convert_camera_convention


def sample_viewpoints(n_subdiv: int = 0) -> List[Dict[str, Any]]:
    """
    Sample viewpoints using icosphere subdivision (without perturbations).
    
    Used for template generation during onboarding. Returns only base viewpoints
    from icosphere sampling, without the perturbations used in dataset generation.
    
    Args:
        n_subdiv: Number of icosphere subdivisions (0: 42 templates, 1: 162 templates)
        
    Returns:
        List of template dictionaries with:
            - 'pose_cv': 4x4 camera pose in OpenCV convention (C2W, default/storage)
            - 'pose_gl': 4x4 camera pose in OpenGL convention (C2W, for PyRender)
            - 'view_index': Template index
    """
    # Reuse existing icosphere sampling
    angles, positions = get_icosphere_camera_positions(n_subdiv=n_subdiv)
    
    radius = 1.2
    target = np.array([0.0, 0.0, 0.0])
    
    templates = []
    for idx, pos_tuple in enumerate(positions):
        # Normalize position
        pos_vec = np.array(pos_tuple)
        norm = np.linalg.norm(pos_vec)
        if norm < 1e-6:
            pos_norm = np.array([0.0, 0.0, 1.0])  # fallback
        else:
            pos_norm = pos_vec / norm
            
        camera_pos_base = radius * pos_norm
        
        # Standard look-at with Z-up world (OpenGL)
        pose_gl = look_at_matrix_opengl(camera_pos_base, target)
        # Convert to OpenCV for storage (default convention)
        pose_cv = convert_camera_convention(pose_gl, is_c2w=True)
        
        templates.append({
            "pose_cv": pose_cv,  # OpenCV C2W (default/storage)
            "pose_gl": pose_gl,  # OpenGL C2W (for PyRender)
            "view_index": idx
        })
    
    return templates


def get_icosphere_camera_positions(n_subdiv: int = 1) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float, float]]]:
    """
    Generate camera positions using Blender's icosphere primitive.
    
    Args:
        n_subdiv: Number of subdivisions to apply to the icosphere
        
    Returns:
        Tuple of (angles, positions) where:
        - angles: List of (elevation, azimuth) tuples
        - positions: List of (x, y, z) tuples
    """
    # Clear existing mesh objects to avoid conflicts
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    
    # Construct an icosphere
    bpy.ops.mesh.primitive_ico_sphere_add(location=(0, 0, 0), enter_editmode=True)
    
    icos = bpy.context.object
    me = icos.data
    
    # Cut away lower part
    bm = bmesh.from_edit_mesh(me)
    sel = [v for v in bm.verts if v.co[2] < 0]
    bmesh.ops.delete(bm, geom=sel, context="FACES")
    bmesh.update_edit_mesh(me)
    
    # Subdivide and move new vertices out to the surface of the sphere
    for i in range(n_subdiv):
        bpy.ops.mesh.subdivide()
        bm = bmesh.from_edit_mesh(me)
        for v in bm.verts:
            l = math.sqrt(v.co[0] ** 2 + v.co[1] ** 2 + v.co[2] ** 2)
            v.co[0] /= l
            v.co[1] /= l
            v.co[2] /= l
        bmesh.update_edit_mesh(me)
    
    # Cut away zero elevation
    bm = bmesh.from_edit_mesh(me)
    sel = [v for v in bm.verts if v.co[2] <= 0]
    bmesh.ops.delete(bm, geom=sel, context="FACES")
    bmesh.update_edit_mesh(me)
    
    # Convert vertex positions to az, el
    positions = []
    angles = []
    bm = bmesh.from_edit_mesh(me)
    for v in bm.verts:
        x = v.co[0]
        y = v.co[1]
        z = v.co[2]
        az = math.atan2(x, y)  # *180./math.pi
        el = math.atan2(z, math.sqrt(x**2 + y**2))  # *180./math.pi
        angles.append((el, az))
        positions.append((x, y, z))
    
    bpy.ops.object.editmode_toggle()
    
    # Sort positions, first by az and el
    data = list(zip(angles, positions))
    data = sorted(data)
    positions = [y for x, y in data]
    angles = sorted(angles)
    
    # Clean up: delete the icosphere object
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    
    return angles, positions


def look_at_matrix_opengl(camera_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Create a camera-to-world transform in OpenGL convention (camera looks along -Z, +Y up).

    Args:
        camera_pos: Camera position in world coordinates
        target: Target point the camera looks at

    Returns:
        4x4 camera-to-world transformation matrix (OpenGL convention)
    """
    # OpenGL look-at (GLM style):
    # f = normalize(target - eye)
    # s = normalize(cross(f, up))
    # u = cross(s, f)
    # Camera-to-world rotation columns = [s, u, -f]
    eye = camera_pos
    center = target
    world_up = np.array([0.0, 0.0, 1.0])  # Use Z-up to match BOP model/world up

    f = center - eye
    f_norm = np.linalg.norm(f)
    if f_norm == 0.0:
        f = np.array([0.0, 0.0, -1.0])
        f_norm = 1.0
    f = f / f_norm

    s = np.cross(f, world_up)
    s_norm = np.linalg.norm(s)
    if s_norm == 0.0:
        # f parallel to up; pick an arbitrary orthogonal right
        s = np.array([1.0, 0.0, 0.0])
        s_norm = 1.0
    s = s / s_norm

    u = np.cross(s, f)
    u = u / np.linalg.norm(u)

    # -f due to OpenGL camera looking along -Z
    rotation = np.column_stack([s, u, -f])

    # By placing the camera's world position directly into the translation column of the matrix, 
    # we define a matrix where the origin (0,0,0) maps to the camera's position in the world.
    # The result is a camera-to-world transform, which is the expected format for pyrender
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = eye
    return transform