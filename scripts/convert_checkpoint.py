#!/usr/bin/env python3
"""
Convert a PosePipelineLightning .ckpt to a standalone .pt inference bundle.

The .pt bundle contains only what is needed for inference:
  - model_config  (filtered PosePipeline constructor config)
  - state_dict    (PosePipeline weights, without the "model." prefix)
  - pnp_transformer_version

It does NOT contain optimizer state, LR schedulers, or any other
training-time data, making it suitable for public release.

Usage:
    python scripts/convert_checkpoint.py \\
        --ckpt experiments/stage2/best.ckpt \\
        --output pretrained/pnp_transformer.pt \\
        [--version 1.0.0]
"""

import argparse
import collections
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.models.pose_pipeline_lightning import STAGE_CONFIGS


def convert(ckpt_path: str, output_path: str, version: str = "1.0.0") -> None:
    """
    Extract a PosePipeline inference bundle from a PosePipelineLightning checkpoint.

    Args:
        ckpt_path:   Path to the source Lightning .ckpt file.
        output_path: Destination path for the .pt bundle.
        version:     Version string embedded in the bundle.
    """
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt    = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {})

    if not hparams:
        raise ValueError(
            f"No 'hyper_parameters' found in '{ckpt_path}'. "
            "Make sure this is a PosePipelineLightning checkpoint."
        )

    full_model_config = hparams.get("model_config", {})
    stage             = hparams.get("stage", "2")

    if stage not in STAGE_CONFIGS:
        raise ValueError(
            f"Unknown training stage '{stage}' in checkpoint. "
            f"Expected one of {list(STAGE_CONFIGS.keys())}."
        )

    # Replicate the stage-based filtering from PosePipelineLightning.__init__
    # to determine which sub-modules were actually built into this checkpoint.
    scfg        = STAGE_CONFIGS[stage]
    ct_enabled  = scfg["ct_enabled"]
    pnp_enabled = scfg["pnp_enabled"]
    estimator   = full_model_config.get("correspondence_estimator", "dino_ct")

    model_config: dict = {
        "crop_size":  full_model_config["crop_size"],
        "patch_size": full_model_config["patch_size"],
        "rope":       full_model_config.get("rope", {}),
    }
    if ct_enabled:
        if estimator == "croco":
            model_config["croco"] = full_model_config.get("croco", {})
        else:
            model_config["dino"]               = full_model_config.get("dino", {})
            model_config["corres_transformer"]  = full_model_config.get("corres_transformer", {})
    if pnp_enabled:
        model_config["pnp_transformer"] = full_model_config.get("pnp_transformer", {})

    # Strip the "model." prefix that PosePipelineLightning adds to all weights.
    raw_sd = ckpt.get("state_dict", {})
    state_dict = collections.OrderedDict(
        (k[len("model."):], v)
        for k, v in raw_sd.items()
        if k.startswith("model.")
    )

    if not state_dict:
        raise ValueError(
            f"No keys starting with 'model.' found in state_dict of '{ckpt_path}'. "
            "The checkpoint may be corrupt or from an incompatible version."
        )

    bundle = {
        "model_config":            model_config,
        "state_dict":              state_dict,
        "pnp_transformer_version": version,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(bundle, output_path)

    ckpt_size_mb  = os.path.getsize(ckpt_path)  / (1024 ** 2)
    pt_size_mb    = os.path.getsize(output_path) / (1024 ** 2)
    n_params      = sum(v.numel() for v in state_dict.values() if isinstance(v, torch.Tensor))

    print(
        f"\nSaved .pt bundle → {output_path}\n"
        f"  Training stage       : {stage}\n"
        f"  Estimator            : {estimator}\n"
        f"  State-dict keys      : {len(state_dict)}\n"
        f"  Total parameters     : {n_params:,}\n"
        f"  Active modules       : {list(model_config.keys())}\n"
        f"  Version              : {version}\n"
        f"  File size (.ckpt)    : {ckpt_size_mb:.1f} MB\n"
        f"  File size (.pt)      : {pt_size_mb:.1f} MB  "
        f"({100 * pt_size_mb / ckpt_size_mb:.0f}% of original)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert a PosePipelineLightning .ckpt to a standalone .pt inference bundle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        help="Path to the source PosePipelineLightning .ckpt file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination path for the .pt bundle.",
    )
    parser.add_argument(
        "--version",
        default="1.0.0",
        help="Version string embedded in the bundle.",
    )
    args = parser.parse_args()
    convert(args.ckpt, args.output, args.version)


if __name__ == "__main__":
    main()
