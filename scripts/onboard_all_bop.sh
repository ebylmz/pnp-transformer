#!/bin/bash

# List of BOP datasets to process
DATASETS=(
    hb
    icbin
    itodd
    lmo
    tless
    tudl
    ycbv
)

ENCODER="croco" # croco or dino

for DATASET in "${DATASETS[@]}"; do
    echo "Processing dataset: ${DATASET}"
    python scripts/onboard_bop_models.py \
        --dataset-name ${DATASET} \
        --bop-dir data/bop_datasets \
        --encoder ${ENCODER} \
        --checkpoint external/croco/pretrained_models/CroCo_V2_ViTLarge_BaseDecoder.pth \
        --num-subdiv 0 \
        --output-dir data/onboarding/${DATASET}_${ENCODER}
done

echo "All datasets processed."
