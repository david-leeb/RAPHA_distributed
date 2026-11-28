#!/bin/bash
# Full-size regression test: image a config and compare with a reference run (about 20 minutes on 4 H100s).
# Run from the repository root:
#     bash tests/run_regression.sh <config> <reference result folder> [number of GPUs, default 4]
# e.g. bash tests/run_regression.sh config/meerkat_4096_220ch_mrop.json <earlier run of the same config>/meerkat
# The reference has to use the same settings (in particular the same spectral_index).
# Two runs of the same code differ by ~50-60 dB (non-deterministic GPU summation), so the
# model images should agree to well above 40 dB.

CONFIG=$1
REF=$2
NGPU=${3:-4}
NAME=$(basename $CONFIG .json)
OUT=results/tests/regression_$NAME
mkdir -p $OUT

torchrun --standalone --nproc_per_node=$NGPU run_imager.py -c $CONFIG --result_path $OUT > $OUT/run.log 2>&1 \
    || { echo "imaging failed, see $OUT/run.log"; exit 1; }
SRC=$(ls -d $OUT/*/ | head -n 1)
python tests/compare_results.py $SRC $REF --min_snr 40 | tee $OUT/compare.log
