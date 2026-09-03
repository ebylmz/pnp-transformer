#!/bin/bash

# Base directories
RESULTS_SRC=~/Projects/xpose/results/transformer
BOP_TOOLKIT=~/Projects/xpose/external/bop_toolkit
BOP_RESULTS_DST=~/Projects/xpose/external/bop_toolkit/results
METHOD_NAME=xpose

DATASETS=(
    lmo
    ycbv
    tless
    icbin
    itodd
    tudl
    # hb # no GT
)

for DATASET in "${DATASETS[@]}"; do
    RESULT_FILE="xpose_${DATASET}-test.csv"

    echo "Processing ${DATASET}..."

    # Copy result file
    cp ${RESULTS_SRC}/${DATASET}/${METHOD_NAME}/${RESULT_FILE} ${BOP_RESULTS_DST}/

    # Run evaluation
    python ${BOP_TOOLKIT}/scripts/eval_bop19_pose.py \
        --result_filenames ${RESULT_FILE}

done

echo "All BOP19 evaluations completed."
