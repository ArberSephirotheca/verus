#!/bin/bash
# Fast tier: run on every change. Deterministic, a few minutes, no OCaml toolchain.
#
#   1. unit tests of the kernel expansion (source/gpu_kernel)
#   2. self-test of the event evaluator
#   3. every kernel-syntax case: verdict and blamed obligation (gpu/tests/kernels/run.sh)
#   4. conformance against the RECORDED reference: twins up to date, verdict classes,
#      protocol events (gpu/tools/conform.py check)
#   5. expansions edited the way a wrong inference would be are rejected by the model
#      (gpu/tools/tamper.py)
#   6. the end-to-end example (host code and kernels) verifies
#
# Needs this tree's Verus (cd source && source ../tools/activate && vargo build --release);
# it must be rebuilt after a change under source/, since the kernel syntax is part of `verus!`.
set -e -o pipefail
cd "$(dirname "$0")/../.."
step() { echo; echo "==== $*"; }
# run a command; show its output only if it fails
quiet() { local out; if ! out=$("$@" 2>&1); then echo "$out"; return 1; fi; }

step "gpu_kernel: unit tests, release build of the command-line tool"
(cd source && quiet cargo test -p verus_gpu_kernel)
(cd source && quiet cargo build --release -p verus_gpu_kernel)
if [ -n "$(find source/gpu_kernel/src source/builtin_macros/src -newer source/target-verus/release/verus -name '*.rs' | head -1)" ]; then
  echo "source/gpu_kernel or source/builtin_macros is newer than the built Verus: rebuild it first" >&2
  echo "  cd source && source ../tools/activate && vargo build --release" >&2
  exit 1
fi
echo "ok"

step "events.py: self-test"
python3 gpu/tools/events.py --self-test

step "kernel-syntax cases (gpu/tests/kernels/run.sh)"
gpu/tests/kernels/run.sh | tail -1

step "conformance against the recorded reference (conform.py check)"
python3 gpu/tools/conform.py check | tail -1

step "nothing generated is trusted (tamper.py)"
python3 gpu/tools/tamper.py | tail -1

step "the end-to-end example (gpu/examples)"
python3 gpu/tools/check.py EX1 verifies gpu/examples/engine_slice.rs

echo; echo "fast tier: OK"
