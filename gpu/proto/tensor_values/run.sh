#!/bin/bash
# Checks the kernels of items.txt against the PROPOSAL gpu_tensor.rs (not against the model).
# One line per item, as gpu/tests/model/run.sh prints them. Exit status 0 iff every line is OK.
#
# usage: ./run.sh        env: VERUS=/path/to/verus
cd "$(dirname "$0")"
fail=0; n=0
while read -r id expect file; do
  case "$id" in
    ''|'#'*) continue;;
  esac
  n=$((n+1))
  python3 check.py "$id" "$expect" "$file" 2>/dev/null || fail=$((fail+1))
done < items.txt
rmdir ../../tools/.tmp 2>/dev/null
echo "---- $n items, $fail mismatches"
[ "$fail" -eq 0 ]
