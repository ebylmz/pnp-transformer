#!/usr/bin/env python3
"""
Generate models_info.json for GSO dataset.

This script calculates model information (diameter, min/max coordinates, etc.)
for each object in the GSO dataset, similar to BOP toolkit's calc_model_info.py.
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
import trimesh
from scipy.spatial.distance import pdist

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.utils.data_utils import load_mesh


def calculate_model_info(mesh_path: str, mesh_units: str = "m", scaling_factor: float = 1.0) -> dict:
    """
    Calculate model information for a single mesh.
    
    Args:
        mesh_path: Path to mesh file (.obj)
    
    Returns:
        Dictionary with model info (diameter, min_x, max_x, etc.)
    """
    # Load mesh
    mesh = load_mesh(mesh_path, mesh_units=mesh_units, scaling_factor=scaling_factor)

    # Get vertices
    if hasattr(mesh, 'vertices'):
        vertices = mesh.vertices
    else:
        # Handle scene with multiple meshes
        vertices = []
        for geom in mesh.geometry.values():
            if hasattr(geom, 'vertices'):
                vertices.append(geom.vertices)
        vertices = np.vstack(vertices) if vertices else np.array([])
    
    if len(vertices) == 0:
        raise ValueError(f"No vertices found in mesh: {mesh_path}")
    
    # Calculate bounding box
    min_coords = vertices.min(axis=0)
    max_coords = vertices.max(axis=0)
    
    # Calculate diameter (maximum distance between any two points on bbox)
    bbox_corners = np.array([
        [min_coords[0], min_coords[1], min_coords[2]],
        [min_coords[0], min_coords[1], max_coords[2]],
        [min_coords[0], max_coords[1], min_coords[2]],
        [min_coords[0], max_coords[1], max_coords[2]],
        [max_coords[0], min_coords[1], min_coords[2]],
        [max_coords[0], min_coords[1], max_coords[2]],
        [max_coords[0], max_coords[1], min_coords[2]],
        [max_coords[0], max_coords[1], max_coords[2]],
    ])
    
    # Compute all pairwise distances
    distances = pdist(bbox_corners)
    diameter = float(distances.max())
    
    # Model info in BOP format (all in mm)
    # TODO: Ensure mm convention is consistent with GSO
    model_info = {
        'diameter': diameter * 1000,  # Convert m to mm
        'min_x': float(min_coords[0] * 1000),
        'min_y': float(min_coords[1] * 1000),
        'min_z': float(min_coords[2] * 1000),
        'max_x': float(max_coords[0] * 1000),
        'max_y': float(max_coords[1] * 1000),
        'max_z': float(max_coords[2] * 1000),
        'size_x': float((max_coords[0] - min_coords[0]) * 1000),
        'size_y': float((max_coords[1] - min_coords[1]) * 1000),
        'size_z': float((max_coords[2] - min_coords[2]) * 1000),
    }
    
    return model_info


def discover_gso_models(gso_dir: Path, split: str = "normalized", gso_models_path: str = "data/MegaPose-GSO/gso_models.json") -> list:
    """Discover GSO models from filesystem."""
    models_dir = gso_dir / f"models_{split}"
    
    if not models_dir.exists():
        raise ValueError(f"Models directory not found: {models_dir}")
    
    # Load GSO model mapping to get official object IDs
    gso_models_file = Path(gso_models_path)
    if not gso_models_file.exists():
        raise ValueError(f"GSO models mapping not found: {gso_models_file}")
    
    with open(gso_models_file) as f:
        gso_models = json.load(f)
    
    # Create name to ID mapping
    name_to_id = {}
    for model_info in gso_models:
        object_name = model_info['gso_id']
        name_to_id[object_name] = int(model_info['obj_id'])
    
    # Load invalid meshes list
    invalid_meshes_path = gso_dir / "invalid_meshes.json"
    invalid_ids = set()
    if invalid_meshes_path.exists():
        with open(invalid_meshes_path) as f:
            invalid_ids = set(json.load(f))
    
    models = []
    
    for model_dir in sorted(models_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        
        object_name = model_dir.name
        
        if object_name in invalid_ids:
            continue
        
        # Get official GSO object ID
        if object_name not in name_to_id:
            print(f"Warning: {object_name} not found in gso_models.json, skipping")
            continue
        
        object_id = name_to_id[object_name]
        
        model_path = model_dir / "meshes" / "model.obj"
        if not model_path.exists():
            continue
        
        models.append({
            'object_id': object_id,
            'object_name': object_name,
            'model_path': str(model_path),
        })
    
    return models


def main():
    parser = argparse.ArgumentParser(description="Generate models_info.json for GSO dataset")
    parser.add_argument(
        "--gso-dir",
        type=str,
        default="data/google_scanned_objects",
        help="Path to GSO dataset directory"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output JSON file path (default: <gso-dir>/models_normalized/models_info.json)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="normalized",
        choices=["orig", "normalized", "bop-renderer_scale=0.1"],
        help="GSO split to use"
    )
    parser.add_argument(
        "--gso-models-json",
        type=str,
        default="data/MegaPose-GSO/gso_models.json",
        help="Path to gso_models.json file with official object IDs"
    )
    
    args = parser.parse_args()
    
    gso_dir = Path(args.gso_dir)
    
    # Determine output file
    if args.output_file:
        output_file = Path(args.output_file)
    else:
        output_file = gso_dir / f"models_{args.split}" / "models_info.json"
    
    print(f"Generating models_info.json for GSO dataset")
    print(f"  GSO directory: {gso_dir}")
    print(f"  Split: {args.split}")
    print(f"  Output file: {output_file}")
    
    # Discover models
    print(f"\nDiscovering GSO models...")
    models = discover_gso_models(gso_dir, args.split, args.gso_models_json)
    print(f"Found {len(models)} valid GSO objects")
    
    # Calculate model info for each object
    models_info = {}
    
    print(f"\nCalculating model information...")
    for model in tqdm(models, desc="Processing models"):
        object_id = model['object_id']
        model_path = model['model_path']
        
        try:
            model_info = calculate_model_info(model_path, mesh_units="m", scaling_factor=0.1)
            models_info[str(object_id)] = model_info
        except Exception as e:
            print(f"\nError processing {model_path}: {e}")
            continue
    
    # Save to JSON
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(models_info, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Successfully generated models_info.json")
    print(f"  Total objects: {len(models_info)}")
    print(f"  Output file: {output_file}")
    print(f"{'='*60}")
    

if __name__ == "__main__":
    main()
