#!/bin/bash
# The red team's completeness probes and controls (redteam-audit/a09..a12), ported to the
# repaired API. "truth" is the WarpDRF ground truth (should a complete checker accept the
# kernel?), "checker" is what the complete checker says. A09 and A10 are known INCOMPLETENESS
# (true WarpDRF kernels that cannot be expressed or discharged); the repair did not change them.
cd "$(dirname "$0")/.."
item() {  # id truth file note
  line=$(python3 ../../tools/check.py "$1" verifies "regress/completeness/$3" 2>/dev/null)
  obs=$(echo "$line" | sed -n 's/.*observed=\([a-z]*\).*/\1/p')
  layers=$(echo "$line" | sed -n 's/.*\(\[verus=[^]]*\]\).*/\1/p')
  flag="agree"; [ "$obs" != "$2" ] && flag="DISAGREE"
  printf "%-4s truth=%-8s checker=%-8s %-8s %s  %s\n" "$1" "$2" "$obs" "$flag" "$layers" "$4"
}
item A09 verifies a09_incomplete_block_uniform_memory_guard.rs "block-uniform guard that depends on memory: not expressible"
item A10 verifies a10_incomplete_memory_precondition.rs "launch contract about memory contents: cannot be discharged"
item A11 verifies a11_partial_warp.rs "partial last warp with full-mask primitives (accepted by design)"
item A12 rejected a12_machine_integers.rs "32-bit wrap-around makes two threads collide: caught"
rmdir ../../tools/.tmp 2>/dev/null
exit 0
