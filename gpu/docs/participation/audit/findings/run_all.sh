#!/bin/bash
# Re-runs every reproduction in this directory with the patched Verus and prints, for each,
# the exact command and the errors / the result line.
#   *__harness.rs      : real library (gpu/lib/gpu.rs); a crate root like the one
#                        harness.py generates is written to ./roots/NAME/kcrate.rs and checked
#                        with --no-cheating --no-external-by-default
#   *__no_cheating.rs  : run with --no-cheating
#   everything else    : verus --crate-type=lib FILE
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../../.." && pwd)
V=${VERUS:-$REPO/source/target-verus/release/verus}
GPU=$REPO/gpu/lib/gpu.rs
cd "$HERE"
show() { grep -E '^(error|verification results)' | grep -v 'aborting due' | sed 's/^/    /'; }
for f in *.rs; do
  name=${f%.rs}
  case "$name" in
    *__harness)
      mkdir -p roots/$name
      cat > roots/$name/kcrate.rs <<EOR
// same shape as the root that gpu/tools/harness.py generates
#[path = "$GPU"]
mod gpu;

#[verus::untrusted]
#[forbid(unsafe_code)]
#[path = "$HERE/$f"]
pub mod kernel;
EOR
      echo "\$ cd $HERE/roots/$name && verus --crate-type=lib --no-cheating --no-external-by-default kcrate.rs"
      (cd roots/$name && $V --crate-type=lib --no-cheating --no-external-by-default kcrate.rs 2>&1 | show)
      ;;
    *__no_cheating)
      echo "\$ verus --crate-type=lib --no-cheating $f"
      $V --crate-type=lib --no-cheating $f 2>&1 | show
      ;;
    *)
      echo "\$ verus --crate-type=lib $f"
      $V --crate-type=lib $f 2>&1 | show
      ;;
  esac
done
# cross-crate
cd F06_cross_crate
echo "\$ (F06_cross_crate) verus --crate-type=lib --crate-name cratea --export cratea.vir --compile cratea.rs"
$V --crate-type=lib --crate-name cratea --export cratea.vir --compile cratea.rs 2>&1 | show
echo "\$ (F06_cross_crate) verus --crate-type=lib --crate-name crateb --import cratea=cratea.vir --extern cratea=libcratea.rlib crateb.rs"
$V --crate-type=lib --crate-name crateb --import cratea=cratea.vir --extern cratea=libcratea.rlib crateb.rs 2>&1 | show
echo "\$ (F06_cross_crate) verus --crate-type=lib onecrate.rs     # control: the same code in one crate"
$V --crate-type=lib onecrate.rs 2>&1 | show
echo "\$ (F06_cross_crate) verus --crate-type=lib --crate-name cratec --export cratec.vir --compile cratec.rs"
$V --crate-type=lib --crate-name cratec --export cratec.vir --compile cratec.rs 2>&1 | show
echo "\$ (F06_cross_crate) verus --crate-type=lib --crate-name crated --import cratec=cratec.vir --extern cratec=libcratec.rlib crated.rs"
$V --crate-type=lib --crate-name crated --import cratec=cratec.vir --extern cratec=libcratec.rlib crated.rs 2>&1 | show
echo "\$ (F06_cross_crate) verus --crate-type=lib onecrate2.rs    # control: the same code in one crate"
$V --crate-type=lib onecrate2.rs 2>&1 | show
