#!/bin/bash
# Checks kernels against the PROPOSAL gpu_async.rs (not against the model). One line per
# item, as gpu/tests/model/run.sh prints them. Exit status 0 iff every line is OK.
#
# usage: ./run.sh            the items of this directory (items.txt)
#        ./run.sh --model    the items of gpu/tests/model: each must come out as it does
#                            against the model (A14 and V7n do not: see items.txt)
#        ./run.sh --kernels  the items of gpu/tests/kernels, likewise
# env: VERUS=/path/to/verus  GPU_JOBS=N (items at a time)
cd "$(dirname "$0")"
items=items.txt
if [ "$1" = "--model" ]; then items=../../tests/model/items.txt; shift; fi
if [ "$1" = "--kernels" ]; then items=../../tests/kernels/items.txt; shift; fi
exec python3 -c '
import os, sys
here = os.getcwd()
sys.path.insert(0, os.path.join(here, "..", "..", "tools"))
import run_items
run_items.CHECK = os.path.join(here, "check.py")
sys.exit(run_items.main(sys.argv[1:]))
' "$items" "$@"
