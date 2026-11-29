#!/bin/bash
# Re-runs the reproductions of the independent review and checks that exactly the ones listed
# in expected_accepted.txt are still accepted.   usage: VERUS=/path/to/patched/verus ./check.sh
cd "$(dirname "$0")"
out=$(mktemp)
(cd findings && bash run_all.sh) > "$out" 2>&1
awk '/^\$/{cmd=$0} /verification results::.*, 0 errors/{print cmd}' "$out" \
  | sed -E 's|.*roots/([A-Za-z0-9_]+) .*|\1.rs|; s|.*\(F06_cross_crate\).* ([a-z0-9]+)\.rs.*|F06_cross_crate/\1.rs|; s|^\$ verus --crate-type=lib (--no-cheating )?||' \
  | sort -u > "$out.got"
grep -v '^#' expected_accepted.txt | awk 'NF{print $1}' | sort -u > "$out.want"
if diff "$out.want" "$out.got" > "$out.diff"; then
  echo "review reproductions: $(grep -c '^\$' "$out") commands; accepted exactly the $(wc -l < "$out.want") expected ones"
  rc=0
else
  echo "MISMATCH (< expected to be accepted, > accepted now):"; cat "$out.diff"; rc=1
fi
rm -f "$out" "$out.got" "$out.want" "$out.diff"
exit $rc
