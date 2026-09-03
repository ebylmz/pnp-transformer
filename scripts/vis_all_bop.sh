#!/bin/bash

VIS_TYPE="contour" # "overlay", "contour", "depth_diff", "depth_heatmap", "bbox3d"
VIS_SOURCE="est" # "gt" or "est"

DATASETS=(
    lmo
    ycbv
    tless
    icbin
    tudl
    # itodd
    # hb
)

for DATASET in "${DATASETS[@]}"; do
    echo "Visualizing dataset: $DATASET"
    
    python external/bop_toolkit/scripts/vis_poses.py $VIS_SOURCE \
        --vis_types $VIS_TYPE \
        --result_filename xpose_${DATASET}-test.csv
        
done 

echo "All visualizations completed."