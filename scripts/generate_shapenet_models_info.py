#!/usr/bin/env python3
"""
Generate models_info.json for the MegaPose-ShapeNetCore dataset.

This script calculates model information (diameter, min/max coordinates, etc.)
for each object in the ShapeNetCore dataset using the same convention as
BOP toolkit's calc_model_info.py.

ShapeNet mesh layout expected by MegaPose (bop-renderer pre-scaled):
    <shapenet_dir>/models_bop-renderer_scale=0.1/<synset_id>/<source_id>/models/model_normalized_scaled.ply

The shapenet_models.json mapping file (downloaded alongside the dataset shards)
provides the official obj_id for each (synset_id, source_id) pair.
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import pdist

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.utils.data_utils import load_mesh


# Sub-directory name within the ShapeNet root that holds the BOP-scaled meshes.
MODELS_SUBDIR = "models_orig"

# Mesh filename used in the BOP-scaled ShapeNet models.
MESH_FILENAME = "model_normalized.obj"


def calculate_model_info(mesh_path: str) -> dict:
    """
    Calculate model information for a single mesh.

    Vertices are assumed to be already in metres (the bop-renderer_scale=0.1
    directory contains meshes that have been pre-scaled; no additional scaling
    is applied here).  All output values are stored in millimetres following
    BOP convention.

    Args:
        mesh_path: Path to the mesh file (.ply).

    Returns:
        Dictionary with model info: diameter, min/max/size per axis (all mm).
    """
    # Meshes are pre-scaled to metres; load with no extra conversion.
    mesh = load_mesh(mesh_path, mesh_units="m", scaling_factor=0.1)

    if hasattr(mesh, "vertices"):
        vertices = mesh.vertices
    else:
        # Trimesh Scene with multiple geometries
        parts = [g.vertices for g in mesh.geometry.values() if hasattr(g, "vertices")]
        vertices = np.vstack(parts) if parts else np.array([])

    if len(vertices) == 0:
        raise ValueError(f"No vertices found in mesh: {mesh_path}")

    min_coords = vertices.min(axis=0)
    max_coords = vertices.max(axis=0)

    # Diameter = maximum pairwise distance across bounding-box corners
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
    diameter = float(pdist(bbox_corners).max())

    return {
        "diameter": diameter * 1000,            # m → mm
        "min_x": float(min_coords[0] * 1000),
        "min_y": float(min_coords[1] * 1000),
        "min_z": float(min_coords[2] * 1000),
        "max_x": float(max_coords[0] * 1000),
        "max_y": float(max_coords[1] * 1000),
        "max_z": float(max_coords[2] * 1000),
        "size_x": float((max_coords[0] - min_coords[0]) * 1000),
        "size_y": float((max_coords[1] - min_coords[1]) * 1000),
        "size_z": float((max_coords[2] - min_coords[2]) * 1000),
    }


def discover_shapenet_models(shapenet_dir: Path, shapenet_models_path: str) -> list:
    """
    Discover ShapeNet models from the BOP-scaled directory.

    Reads ``shapenet_models.json`` to get the official obj_id for each
    (synset_id, source_id) pair, then verifies the mesh file exists on disk.

    Args:
        shapenet_dir: Root of the ShapeNet dataset directory.
        shapenet_models_path: Path to shapenet_models.json.

    Returns:
        List of dicts: {object_id, synset_id, source_id, model_path}.
    """
    models_dir = shapenet_dir / MODELS_SUBDIR

    if not models_dir.exists():
        raise ValueError(
            f"BOP-scaled models directory not found: {models_dir}\n"
            f"Expected sub-directory: {MODELS_SUBDIR}"
        )

    with open(shapenet_models_path) as f:
        shapenet_models = json.load(f)

    models = []
    missing = 0

    for entry in shapenet_models:
        obj_id = int(entry["obj_id"])
        synset_id = entry["shapenet_synset_id"]
        source_id = entry["shapenet_source_id"]

        mesh_path = models_dir / synset_id / source_id / "models" / MESH_FILENAME

        if not mesh_path.exists():
            missing += 1
            continue

        models.append({
            "object_id": obj_id,
            "synset_id": synset_id,
            "source_id": source_id,
            "model_path": str(mesh_path),
        })

    if missing:
        print(f"Warning: {missing} model(s) not found on disk — skipped.")

    return models


def main():
    parser = argparse.ArgumentParser(
        description="Generate models_info.json for the MegaPose-ShapeNetCore dataset"
    )
    parser.add_argument(
        "--shapenet-dir",
        type=str,
        default="data/shapenetcorev2",
        help=(
            "Root directory of the ShapeNetCore dataset. "
            f"Must contain the '{MODELS_SUBDIR}' sub-directory."
        ),
    )
    parser.add_argument(
        "--shapenet-models-json",
        type=str,
        default="data/MegaPose-ShapeNetCore/shapenet_models.json",
        help="Path to shapenet_models.json downloaded with the MegaPose-ShapeNetCore shards.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help=(
            "Output JSON file path. "
            "Defaults to <shapenet-dir>/models_orig/models_info.json"
        ),
    )

    args = parser.parse_args()

    shapenet_dir = Path(args.shapenet_dir)

    output_file = (
        Path(args.output_file)
        if args.output_file
        else shapenet_dir / MODELS_SUBDIR / "models_info.json"
    )

    print("Generating models_info.json for MegaPose-ShapeNetCore")
    print(f"  ShapeNet directory : {shapenet_dir}")
    print(f"  Models sub-dir     : {MODELS_SUBDIR}")
    print(f"  shapenet_models.json: {args.shapenet_models_json}")
    print(f"  Output file        : {output_file}")

    print("\nDiscovering ShapeNet models …")
    models = discover_shapenet_models(shapenet_dir, args.shapenet_models_json)
    print(f"Found {len(models)} valid ShapeNet objects")

    models_info = {}

    print("\nCalculating model information …")
    for model in tqdm(models, desc="Processing models"):
        obj_id = model["object_id"]
        try:
            info = calculate_model_info(model["model_path"])
            models_info[str(obj_id)] = info
        except Exception as e:
            print(f"\nError processing obj {obj_id} ({model['model_path']}): {e}")
            continue

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(models_info, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Successfully generated models_info.json")
    print(f"  Total objects processed : {len(models_info)}")
    print(f"  Output file             : {output_file}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
