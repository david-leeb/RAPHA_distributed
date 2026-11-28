#!/bin/bash
# Quick tests (about 10 minutes on a node with 4 GPUs). Run from the repository root:
#     bash tests/run_tests.sh [number of GPUs, default 4]
# 1. operator tests (adjoint, layouts, spectral index) on 1 GPU and on all GPUs
# 2. meerkat_debug imaging (10 channels, 10 iterations) on 1 GPU and on all GPUs: same result
# Logs and results go to results/tests/.

NGPU=${1:-4}
OUT=results/tests
mkdir -p $OUT
status=0

run() {   # run <name> <command...>: log to $OUT/<name>.log, remember failures
    name=$1; shift
    echo "=== $name"
    "$@" > $OUT/$name.log 2>&1
    rc=$?
    grep -E "^(PASS|FAIL)|tests passed|Traceback|Error" $OUT/$name.log
    [ $rc -ne 0 ] && { echo "    -> FAILED (exit $rc), see $OUT/$name.log"; status=1; }
}

run operators_1gpu torchrun --standalone --nproc_per_node=1 tests/test_operators.py -c config/meerkat_debug.json
run operators_${NGPU}gpu torchrun --standalone --nproc_per_node=$NGPU tests/test_operators.py -c config/meerkat_debug.json

for n in 1 $NGPU; do
    run imaging_debug_${n}gpu torchrun --standalone --nproc_per_node=$n run_imager.py \
        -c config/meerkat_debug.json --result_path $OUT/debug_${n}gpu
done
# the distributed run has to reproduce the single-GPU run (only summation order differs)
run compare_debug python tests/compare_results.py $OUT/debug_${NGPU}gpu/meerkat $OUT/debug_1gpu/meerkat --min_snr 60

[ $status -eq 0 ] && echo "ALL TESTS PASSED" || echo "SOME TESTS FAILED"
exit $status
