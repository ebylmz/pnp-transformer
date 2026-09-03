#!/usr/bin/env python3
"""
Generate templates for MegaPose-ShapeNetCore dataset.

This script generates 42 template views (icosphere subdivision level 0) for
each ShapeNet object and saves them in the standard onboarding format expected
by MegaPoseSceneDataset._load_template():

    <output_dir>/
        template_poses.npy          # (N, 4, 4) W2C poses, shared across all objects
        camera_config.json          # shared camera intrinsics
        renderer_config.json        # renderer metadata
        obj_<id:06d>/
            rgb/<idx:04d>.png
            depth/<idx:04d>.png
            mask/<idx:04d>.png
            surface_points.npy      # (1024, 3) object-space metres
            model_info.json         # diameter_m, diameter_mm

ShapeNet mesh layout:
    <shapenet_dir>/models_orig/<synset_id>/<source_id>/models/model_normalized.obj


Reference:
    https://github.com/thodan/bop_toolkit/blob/master/docs/bop_challenge_2023_training_datasets.md
"""

import gc
import json
import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.data.template_generator import TemplateGenerator


# Sub-directory name within the ShapeNet root that holds the normalized .obj files
MODELS_SUBDIR = "models_orig"

# Mesh filename used in the normalized ShapeNet models.
MESH_FILENAME = "model_normalized.obj"


def discover_shapenet_models(shapenet_dir: Path, shapenet_models_path: str) -> list:
    """
    Discover ShapeNet models from the original normalized directory.

    Reads ``shapenet_models.json`` to obtain the canonical obj_id for every
    (synset_id, source_id) pair, then verifies the mesh file exists on disk.

    Args:
        shapenet_dir: Root of the ShapeNetCore dataset.
        shapenet_models_path: Path to shapenet_models.json.

    Returns:
        List of dicts: {object_id, synset_id, source_id, model_path}.
    """
    models_dir = shapenet_dir / MODELS_SUBDIR

    if not models_dir.exists():
        raise ValueError(
            f"Original normalized models directory not found: {models_dir}\n"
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
        description="Generate templates for ShapeNet objects (MegaPose-ShapeNetCore)"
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
        "--output-dir",
        type=str,
        default="data/onboarding/shapenet",
        help="Output directory for templates (default: data/onboarding/shapenet).",
    )
    parser.add_argument(
        "--num-subdiv",
        type=int,
        default=0,
        help="Icosphere subdivision level (0 → 42 templates, 1 → 162 templates).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for rendering (default: cuda).",
    )
    parser.add_argument(
        "--n-surface-points",
        type=int,
        default=1024,
        help="Number of surface points sampled per object (saved as surface_points.npy).",
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Start object index — useful for resuming an interrupted run.",
    )
    parser.add_argument(
        "--end-idx",
        type=int,
        default=None,
        help="End object index (exclusive). Defaults to all objects.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------------------
    # Discover models
    # -----------------------------------------------------------------
    print(f"\nDiscovering ShapeNet models from {args.shapenet_dir} …")
    models = discover_shapenet_models(Path(args.shapenet_dir), args.shapenet_models_json)
    print(f"Found {len(models)} valid ShapeNet objects on disk")

    # -----------------------------------------------------------------
    # Determine processing range (supports resuming)
    # -----------------------------------------------------------------
    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx is not None else len(models)
    end_idx = min(end_idx, len(models))

    print(f"\nProcessing objects {start_idx} - {end_idx - 1} "
          f"({end_idx - start_idx} total)")

    # -----------------------------------------------------------------
    # Load models_info for diameter persistence
    # -----------------------------------------------------------------
    models_info_path = (
        Path(args.shapenet_dir) / MODELS_SUBDIR / "models_info.json"
    )
    models_info = {}
    if models_info_path.exists():
        with open(models_info_path) as f:
            models_info = json.load(f)
        print(f"Loaded models_info for {len(models_info)} objects from {models_info_path}")
    else:
        print(
            f"Warning: models_info.json not found at {models_info_path}. "
            "Run: python scripts/generate_shapenet_models_info.py\n"
            "Continuing without diameter metadata — model_info.json will not be written."
        )

    # -----------------------------------------------------------------
    # Initialise template generator
    # -----------------------------------------------------------------
    num_templates = 42 * (4 ** args.num_subdiv)
    print(f"\nInitialising template generator …")
    print(f"  Output directory  : {args.output_dir}")
    print(f"  Icosphere subdiv  : {args.num_subdiv} ({num_templates} templates/object)")
    print(f"  Surface points    : {args.n_surface_points}")
    print(f"  Device            : {args.device}")

    generator = TemplateGenerator(
        output_dir=args.output_dir,
        num_subdiv=args.num_subdiv,
        zoom=0.15,   # same zoom as GSO — meshes are at the same scale after 0.1 pre-scaling
        device=args.device,
        n_surface_points=args.n_surface_points,
    )

    # -----------------------------------------------------------------
    # Generate templates
    # -----------------------------------------------------------------
    results = []
    failed_objects = []

    for idx in tqdm(range(start_idx, end_idx), desc="Generating templates"):
        model = models[idx]
        obj_id = model["object_id"]
        synset_id = model["synset_id"]
        source_id = model["source_id"]
        model_path = model["model_path"]

        try:
            result = generator.generate_templates_for_model(
                model_path=model_path,
                object_id=obj_id,
                mesh_units="m",
                scaling_factor=0.1,
                models_info=models_info if models_info else None,
            )

            results.append({
                "object_id": obj_id,
                "synset_id": synset_id,
                "source_id": source_id,
                "num_templates": result["num_templates"],
            })

        except Exception as e:
            import traceback
            print(f"\nFailed to generate templates for obj {obj_id} "
                  f"({synset_id}/{source_id}): {e}")
            traceback.print_exc()
            failed_objects.append({
                "object_id": obj_id,
                "synset_id": synset_id,
                "source_id": source_id,
                "error": str(e),
            })
            continue

        # Periodic renderer reset to prevent VRAM accumulation
        if (idx + 1) % 10 == 0:
            generator.renderer.reset_renderer()
            gc.collect()

    # Final cleanup
    generator.renderer.reset_renderer()
    gc.collect()

    # -----------------------------------------------------------------
    # Save summary
    # -----------------------------------------------------------------
    summary_path = os.path.join(args.output_dir, "generation_summary.json")
    summary = {
        "dataset": "MegaPose-ShapeNetCore",
        "total_processed": end_idx - start_idx,
        "successful": len(results),
        "failed": len(failed_objects),
        "num_templates_per_object": num_templates,
        "models_subdir": MODELS_SUBDIR,
        "mesh_filename": MESH_FILENAME,
        "results": results,
        "failed_objects": failed_objects,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Template generation complete!")
    print(f"  Successful : {len(results)}/{end_idx - start_idx}")
    print(f"  Failed     : {len(failed_objects)}/{end_idx - start_idx}")
    print(f"  Summary    : {summary_path}")
    print(f"{'=' * 60}")

    if failed_objects:
        print("\nFailed objects:")
        for obj in failed_objects:
            print(
                f"  - obj {obj['object_id']:06d}  "
                f"({obj['synset_id']}/{obj['source_id']}): {obj['error']}"
            )


if __name__ == "__main__":
    main()
