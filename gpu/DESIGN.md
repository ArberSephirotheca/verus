# Verus for GPU: design

What the boundaries are, and the rules that must keep holding. Decisions and their reasons
are in `rfcs/`. What can be checked is a check (`gpu/x`), not a sentence here.

## What is proved

A kernel is written per thread, as in CUDA, and launched by an ordinary call (`README.md` has
an example). About a kernel Verus proves the WarpDRF contract: no data race under the phase
rule (Condition 1), complete participation in every barrier and warp collective (Condition
2), and memory safety of every access. By the WarpDRF theorem the kernel then behaves like
its sequential reference execution. About the host it proves what the host's own
specifications say, including the precondition of every launch. Where the kernel's stores
are expressions of loaded values, the launch also tells the host what the kernel left in
memory.

## The pieces

| Piece | Where | Trusted |
|---|---|---|
| Verus | `source/` (upstream) | yes |
| Participation pass (Condition 2, structural part) and the kernel profile | `source/vir/src/warp_participation.rs`, `gpu/tools/harness.py` | yes |
| GPU model: launches, phases, footprints, schedules, values, launch rules | `gpu/lib/gpu.rs` | yes |
| Kernel syntax `kernel fn`: expansion, and the inference ported from faial-subgroup | `source/gpu_kernel` | no |
| Kernels and host code | user crates, `gpu/tests`, `gpu/examples` | no |
| The original faial-subgroup | outside this tree, at the commit the records name | reference only |

```
kernel fn  --verus! (gpu_kernel::expand)-->  struct K + impl Protocol for K + impl Kernel for K
                                             + K::launch                      (ordinary Verus items)
           --Verus-->  participation pass   (Condition 2, structural part)
                       verification         (bounds, every access inside the inferred footprint,
                                             schedules, race freedom, values, launch contracts)
```

The expansion contains what a kernel written by hand against the model spells out
(`gpu/tests/model`): the footprint of every access with its phases, the schedules, the loop
invariants, the race proofs, and for values the promise of every block phase with its
proofs. `gpu/x expand FILE.rs` shows it.

## What the model says about values

- **The same value.** A cell that nobody may write during an interval (a warp phase, a block
  phase, the launch) has one value throughout it, so the threads that load it there get the
  same value. "May write" is read off the write footprints.
- **Which value.** `run.at(buf, i, cp, bp)` is a block's own view of memory when it enters
  block phase `bp`. The kernel promises per block phase what it leaves in the cells it may
  write (`Protocol::next`); every thread proves its part before each barrier and at the end;
  a thread that has left a phase, and the host after the launch, may rely on it.
- **Floats and tensor cores.** A float is its 32 bits. A float operation of the device, and
  each element of a tensor-core product, is the value of an uninterpreted function of its
  operands: the model says which operations were applied to which values in which order, not
  which number comes out. That is the first of two layers of functional correctness; what the
  functions are as numbers is the second, and not in this tree.

## Rules that must keep holding

1. **Nothing generated is trusted.** An expansion uses only what a kernel author could write
   by hand under the kernel profile. A wrong inference can make a correct kernel fail to
   verify; it cannot make a racy kernel verify, or a kernel that computes something else
   keep its postcondition (step `tamper`).
2. **Unsupported means rejected.** A construct the expansion does not handle is an error that
   names the missing capability (`tests/kernels/CAPABILITIES.md`). It is never dropped, and
   the program is never changed to make it fit. A footprint larger than necessary is
   allowed: that is precision, not meaning.
3. **The original is the reference.** Expected results of conformance cases come from running
   faial-subgroup, never from what someone thinks it would say (steps `conform`,
   `reference`).
4. **One run for host and device.** A launch is an ordinary call whose precondition is the
   kernel's `requires`. No contract is written twice.
5. **Stay on the latest Verus.** The branch is rebased on upstream `main`
   (`ci/latest-verus.sh`), and what it changes in upstream files stays small
   (`ci/upstream-files.txt`).

## Not there yet

A backend (verified kernels are not compiled to PTX by this tree). In the kernel syntax:
what a kernel with barrier loops or with locals carried across barriers computes
(`rfcs/0007-values-in-the-kernel-syntax.md`), float operations, tensor cores, clusters,
two- and three-dimensional launches. In the model: values across warp barriers and cluster
barriers, atomics (waiting for a theory). A mechanised proof of the model against the
WarpDRF semantics.
