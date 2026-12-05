#!/bin/bash
# Runs the complete checker on every kernel-syntax item of items.txt and prints one line per item:
#
#   <id> expected=<verifies|rejected> observed=<verifies|rejected> <OK|MISMATCH> [layers] notes
#
# The complete checker (check.py) = Verus with the participation pass, on the crate root that
# harness.py generates (`--no-cheating --no-external-by-default`, kernel module locked
# `#[verus::untrusted]` and `#[forbid(unsafe_code)]`). There is no lint.
# A negative item is OK only if every reported problem is at a place marked `//~ ERROR[tag]`
# in the item file and the tag names the obligation that Verus itself blamed (check.py).
# items.txt contains the benchmark AND the regression items of the red-team review.
# Exit status 0 iff every line is OK.
#
# usage: ./run.sh [ITEMS_FILE] [-j N] [--only ID ...]
# env: VERUS=/path/to/verus  VERUS_EXTRA="extra verus flags"  GPU_JOBS=N (items at a time)
cd "$(dirname "$0")"
exec python3 ../../tools/run_items.py "$@"
