#!/usr/bin/env python3
"""
Generate templates for Google Scanned Objects (GSO) dataset.

This script generates 42 template views for each GSO object using icosphere
sampling, storing them in the same format as existing onboarding.

Rendering configuration according to BOP: https://github.com/thodan/bop_toolkit/blob/master/docs/bop_challenge_2023_training_datasets.md
"""

import os
import sys
import json
import argparse
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.data.template_generator import TemplateGenerator


def discover_gso_models(gso_dir: Path, split: str = "normalized", gso_models_path: str = "data/MegaPose-GSO/gso_models.json") -> list:
    """
    Discover GSO models from filesystem.
    
    Args:
        gso_dir: Path to GSO dataset directory
        split: Split to use (orig, normalized, pointcloud)
        gso_models_path: Path to gso_models.json file with official object IDs
    
    Returns:
        List of dicts with model_path, object_name, object_id
    """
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
        
        # Skip invalid meshes
        if object_name in invalid_ids:
            print(f"Skipping invalid mesh: {object_name}")
            continue
        
        # Get official GSO object ID
        if object_name not in name_to_id:
            print(f"Warning: {object_name} not found in gso_models.json, skipping")
            continue
        
        object_id = name_to_id[object_name]
        
        # Check for model.obj file
        model_path = model_dir / "meshes" / "model.obj"
        if not model_path.exists():
            print(f"Warning: model.obj not found for {object_name}, skipping")
            continue
        
        models.append({
            'object_id': object_id,
            'object_name': object_name,
            'model_path': str(model_path),
        })
    
    return models


def main():
    parser = argparse.ArgumentParser(description="Generate templates for GSO objects")
    parser.add_argument(
        "--gso-dir",
        type=str,
        default="data/google_scanned_objects",
        help="Path to GSO dataset directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/onboarding/gso",
        help="Output directory for templates"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="normalized",
        choices=["orig", "normalized", "bop-renderer_scale=0.1"],
        help="GSO split to use (normalized recommended)"
    )
    parser.add_argument(
        "--gso-models-json",
        type=str,
        default="data/MegaPose-GSO/gso_models.json",
        help="Path to gso_models.json file with official object IDs"
    )
    parser.add_argument(
        "--num-subdiv",
        type=int,
        default=0,
        help="Icosphere subdivision level (0=42 templates, 1=162 templates)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for rendering"
    )
    parser.add_argument(
        "--n-surface-points",
        type=int,
        default=1024,
        help="Number of surface points to sample uniformly per object (saved as surface_points.npy)"
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Start object index (for resuming)"
    )
    parser.add_argument(
        "--end-idx",
        type=int,
        default=None,
        help="End object index (for processing subset)"
    )
    
    args = parser.parse_args()
    
    # Discover GSO models
    print(f"\nDiscovering GSO models from {args.gso_dir}...")
    models = discover_gso_models(Path(args.gso_dir), args.split, args.gso_models_json)
    
    print(f"Found {len(models)} valid GSO objects")
    
    # Create template generator
    print(f"\nInitializing template generator...")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Resolution: 640x480 with fixed intrinsics")
    print(f"  Icosphere subdivision: {args.num_subdiv} ({42 * (4 ** args.num_subdiv)} templates)")
    
    generator = TemplateGenerator(
        output_dir=args.output_dir,
        num_subdiv=args.num_subdiv,
        zoom=0.4,  # GSO zoom factor
        device=args.device,
        n_surface_points=args.n_surface_points,
    )
    
    # Determine object range
    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx is not None else len(models)
    
    print(f"\nProcessing objects {start_idx} to {end_idx-1}...")
    
    # Generate templates for each object
    results = []
    failed_objects = []
    
    for idx in tqdm(range(start_idx, end_idx), desc="Generating templates"):
        model = models[idx]
        object_id = model['object_id']
        object_name = model['object_name']
        model_path = model['model_path']
        
        #print(f"\n[{idx+1}/{end_idx}] Processing: {object_name} (ID: {object_id})")
        #print(f"  Mesh path: {model_path}")
        
        try:
            # Load models_info if not already loaded
            if 'models_info' not in locals():
                #print("Loading models_info...")
                models_info_path = Path(args.gso_dir) / f"models_{args.split}" / "models_info.json"
                if models_info_path.exists():
                    with open(models_info_path) as f:
                        models_info = json.load(f)
                    #print(f"Loaded models_info for {len(models_info)} objects")
                else:
                    print(f"Warning: models_info.json not found, run: python scripts/generate_gso_models_info.py")
                    models_info = {}
            
            # Generate templates
            # GSO models are in meters, need 0.1x scaling for MegaPose GT poses
            result = generator.generate_templates_for_model(
                model_path=model_path,
                object_id=object_id,
                mesh_units="m",        # GSO models are in meters
                scaling_factor=0.1,    # Additional scaling for MegaPose GT (see the link at the beginning of the script for details)
                models_info=models_info if models_info else None
            )
            
            # Store only essential result info (not full data) to save memory
            results.append({
                'object_id': object_id,
                'object_name': object_name,
                'num_templates': result['num_templates']
            })
            
            #print(f"Generated {result['num_templates']} templates")
            
            # Periodic cleanup every 10 models to prevent memory accumulation
            if (idx + 1) % 10 == 0:
                #print(f"Performing periodic cleanup at model {idx + 1}")
                generator.renderer.reset_renderer()
                import gc
                gc.collect()
            
        except Exception as e:
            print(f"Failed to generate templates: {e}")
            import traceback
            traceback.print_exc()
            failed_objects.append({
                'object_id': object_id,
                'object_name': object_name,
                'error': str(e)
            })
            continue
    
    # Final cleanup after all models processed
    #print(f"\nPerforming final cleanup...")
    generator.renderer.reset_renderer()
    import gc
    gc.collect()
    
    # Save summary
    summary_path = os.path.join(args.output_dir, "generation_summary.json")
    summary = {
        'total_objects': end_idx - start_idx,
        'successful': len(results),
        'failed': len(failed_objects),
        'num_templates_per_object': 42 * (4 ** args.num_subdiv),
        'split': args.split,
        'results': results,
        'failed_objects': failed_objects
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Template generation complete!")
    print(f"  Successful: {len(results)}/{end_idx - start_idx}")
    print(f"  Failed: {len(failed_objects)}/{end_idx - start_idx}")
    print(f"  Summary saved to: {summary_path}")
    print(f"{'='*60}")
    
    if failed_objects:
        print("\nFailed objects:")
        for obj in failed_objects:
            print(f"  - {obj['object_name']} (ID: {obj['object_id']}): {obj['error']}")


if __name__ == "__main__":
    main()
