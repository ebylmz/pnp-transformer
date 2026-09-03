#!/bin/bash

DATASET_ROOT="data/bop_datasets"
TEMPLATES_ROOT="data/onboarding"
OUTPUT_DIR="results/xpose"

CHECKPOINT="experiments/pnp_transformer/version_2/checkpoints/best-step0161000-val-total_loss0.5589.ckpt"
POSE_SOLVER="transformer" # ransac or transformer

DATASETS=(
    lmo
    ycbv
    tless
    icbin
    itodd
    tudl
    hb
)

for DATASET in "${DATASETS[@]}"; do
    echo "Evaluating dataset: ${DATASET}"

    python scripts/infer_bop.py \
        --dataset-name ${DATASET} \
        --dataset-root ${DATASET_ROOT} \
        --templates-root ${TEMPLATES_ROOT} \
        --checkpoint ${CHECKPOINT} \
        --pose-solver ${POSE_SOLVER} \
        # --output-dir ${OUTPUT_DIR} \
        # --use-gt-mask
        # --save-visualizations \

done

echo "All evaluations completed."