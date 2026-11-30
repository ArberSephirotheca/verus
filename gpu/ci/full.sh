#!/bin/bash
# Full tier: nightly, and before a rebase on a new Verus is accepted.
#
#   1. the fast tier
#   2. the reference again: faial-subgroup is run on every twin and the result is compared
#      with what is recorded (needs the OCaml toolchain; see gpu/tools/oracle.py)
#   3. the kernels written by hand against the model (regression for the trusted model
#      and for the participation pass)
#   4. the tests of the participation pass and the reproductions of its independent audit
set -e -o pipefail
cd "$(dirname "$0")/../.."
step() { echo; echo "==== $*"; }

gpu/ci/fast.sh

step "the reference, again (oracle.py self-test, conform.py verify-record)"
python3 gpu/tools/oracle.py --self-test
python3 gpu/tools/conform.py verify-record | tail -3
python3 gpu/tools/conform.py benchmark --check

step "hand-encoded kernels (gpu/tests/model/run.sh)"
gpu/tests/model/run.sh | tail -1

step "participation pass: tests and audit reproductions"
(cd source && source ../tools/activate && vargo test --release -p rust_verify_test --test warp_participation 2>&1 | { grep -E "^test result|FAILED" || true; } ; test "${PIPESTATUS[0]}" -eq 0)
gpu/docs/participation/audit/check.sh

echo; echo "full tier: OK"
