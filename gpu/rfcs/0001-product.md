# RFC 0001: the product

Status: decided by the maintainer on 2026-11-29. Details marked *open* are not.

## Decision

The product is an extension of Verus:

1. **Kernel syntax.** GPU kernels are written inside `verus!` with new syntax (`kernel fn`),
   per thread, CUDA-style (RFC 0002).
2. **The WarpDRF check is ported from faial-subgroup into Verus** (RFC 0003). The extension
   does not call the OCaml tool.
3. **A GPU library ships with it**: the trusted model of a launch (`gpu/lib/gpu.rs`) and the
   participation pass in the compiler.
4. **The host side is ordinary Verus.** A launch is a call whose precondition is the
   kernel's `requires`. Host and kernels are verified in one run.
5. **A backend** turns the verified kernel into code the GPU runs. Not started in this tree.

The original faial-subgroup stays outside the product, in two roles: the reference that the
port is measured against (RFC 0004), and the way in for existing CUDA kernels.

## Where it lives

A fork of Verus. Our changes are the branch `gpu`, rebased on upstream `main` (the
maintainer's rule: always the latest Verus). Everything that is not a change to an upstream
file is under `gpu/` or `source/gpu_kernel/`.

On 2026-11-29 the branch is 13 local commits on upstream `f823b28a`, in the worktree
`verus-warpdrf` next to the maintainer's Verus checkout. It has not been pushed anywhere;
where the fork is hosted is the maintainer's to decide (*open*). `gpu/ci/latest-verus.sh`
is the script for following upstream.

## What was dropped

Three early library designs, the first compiler prototype, the red-team folders written
against old interfaces, and generated binaries were deleted on 2026-11-29. The bridge from
faial-subgroup's output to Verus obligations and the experiments on three third-party kernels
are not part of the product; they are kept outside this tree until the maintainer decides
(*open*).

## Not the goal

Verifying third-party kernels one at a time, hardening faial-subgroup, tools around Verus
instead of in it. The work drifted there once; `AGENTS.md` now asks for a check against the
goal before any piece of work starts.
