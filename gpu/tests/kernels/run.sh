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
# usage: ./run.sh [ITEMS_FILE]        env: VERUS=/path/to/verus  VERUS_EXTRA="extra verus flags"
cd "$(dirname "$0")"
ITEMS=${1:-items.txt}
fail=0; n=0
while read -r id expect file; do
  case "$id" in
    '') continue;;
    '#'*) echo "$id $expect $file"; continue;;
  esac
  n=$((n+1))
  python3 ../../tools/check.py "$id" "$expect" "$file" 2>/dev/null || fail=$((fail+1))
done < "$ITEMS"
rmdir ../../tools/.tmp 2>/dev/null
echo "---- $n items, $fail mismatches"
[ "$fail" -eq 0 ]
