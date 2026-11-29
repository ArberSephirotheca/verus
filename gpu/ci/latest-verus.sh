#!/bin/bash
# Latest-Verus tier: does the branch still work on today's upstream Verus?
#
#   1. fetch upstream `main` (anonymously)
#   2. rebase a COPY of this branch onto it, in a scratch worktree next to this checkout
#   3. build there and run the full tier
#
# The branch itself is not touched. On success the last line is the command that moves it.
# A conflict stops the script inside the scratch worktree, to be resolved there.
#
#   UPSTREAM=url   the repository to follow (default: https://github.com/verus-lang/verus)
#   WORK=dir       the scratch worktree (default: ../verus-gpu-latest; removed and recreated)
#
# Needs network access for step 1, the OCaml toolchain of the reference for the full tier,
# and several GB for the second build.
set -e -o pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
UPSTREAM=${UPSTREAM:-https://github.com/verus-lang/verus}
WORK=${WORK:-$(dirname "$REPO")/verus-gpu-latest}

cd "$REPO"
git fetch -q "$UPSTREAM" main
NEW=$(git rev-parse FETCH_HEAD)
BASE=$(git merge-base HEAD FETCH_HEAD)
if [ "$NEW" = "$BASE" ]; then
  echo "the branch is on the latest upstream ($NEW)"
  exit 0
fi
echo "upstream moved: $BASE -> $NEW ($(git rev-list --count "$BASE".."$NEW") commits)"
echo "upstream changes to the files this branch also changes:"
git diff --stat "$BASE" "$NEW" -- $(git diff --name-only "$BASE" HEAD -- source dependencies rust-toolchain.toml) | tail -5

git worktree remove --force "$WORK" 2>/dev/null || true
git branch -f gpu-latest-trial HEAD
git worktree add -q "$WORK" gpu-latest-trial
cd "$WORK"
git rebase "$NEW"

# the solver binary is not part of the tree
if [ -e "$REPO/source/z3" ] && [ ! -e source/z3 ]; then cp -a "$REPO/source/z3" source/z3; fi
(cd source && source ../tools/activate && vargo build --release)
(cd source && cargo build --release -p verus_gpu_kernel)
gpu/ci/full.sh

echo
echo "the branch works on upstream $NEW. To move it:"
echo "  git -C $REPO rebase $NEW && (cd $REPO/source && source ../tools/activate && vargo build --release)"
