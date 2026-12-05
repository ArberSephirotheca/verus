# Verus for GPU: design

Status: living document. It describes the boundaries and the rules that must keep holding.
Decisions and their reasons are in `rfcs/`; how to work on this tree is in `AGENTS.md`.

## What this is

An extension of Verus in which GPU kernels and the host code that launches them are written
in one language and verified in one run. A kernel is written per thread, as in CUDA:

```rust
verus! {

kernel fn saxpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i]);
    }
}

fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(1000);
    let y = dev.alloc(1000);
    saxpy::launch(&mut dev, 4, 256, 1000, 3, &x, &y);   // the kernel's `requires` is checked here
}

} // verus!
```

What is proved about a kernel is the WarpDRF contract: no data race under the phase rule
(Condition 1) and complete participation in every barrier and warp collective (Condition 2),
plus memory safety of every access. By the WarpDRF theorem the kernel then behaves like its
sequential reference execution. What is proved about the host is whatever its own
specifications say, including the precondition of every launch.

## The pieces

| Piece | Where | Trusted |
|---|---|---|
| Verus | `source/` (upstream) | yes |
| Participation pass (Condition 2) and the kernel profile | `source/vir/src/warp_participation.rs` and the attribute plumbing | yes |
| GPU model: launches, phases, footprints, schedules, launch rules | `gpu/lib/gpu.rs` | yes |
| Kernel syntax: `kernel fn`, expanded by `verus!` | `source/gpu_kernel` (called from `source/builtin_macros`) | no |
| Inference ported from faial-subgroup (inside the expansion) | `source/gpu_kernel` | no |
| Kernels and host code | user crates, `gpu/tests` | no |
| The original faial-subgroup | outside this tree, pinned commit | reference only |

## How a kernel is checked

```
kernel fn  --verus! (gpu_kernel::expand)-->  struct K + impl Protocol for K + impl Kernel for K
                                             + K::launch                      (ordinary Verus items)
           --Verus-->  participation pass   (Condition 2, structural part)
                       verification         (bounds, conformance of every access to the inferred
                                             footprint, schedules, race freedom, launch contracts)
```

The expansion contains everything that used to be written by hand against the model: the
footprint of every access with the phases it happens in, the block and warp schedules, the
loop invariants that tie the thread's phase to the loop counters, and the proofs of the race
obligations (one lemma per pair of accesses). It is derived from the kernel body by the port
of faial-subgroup (`rfcs/0003`): `infer.rs` is its inference, `check.rs` its check.

How the port is kept honest: every kernel-syntax case is also printed as CUDA C, the
original faial-subgroup is run on that twin, and its verdict and its protocol are compared
with the port's (`rfcs/0004`, `gpu/tools/conform.py`).

## What the model says about values

The model specifies safety, not results: what a kernel computes is not described, and a
value loaded from memory is in general unknown. One thing is known, because control and
indices can depend on it: **a location that nobody may write during an interval has one
value throughout that interval**, so all threads that load it there get the same value.
"May write" is read off the kernel's write footprints, which every store is checked against,
and which are race free. `Buf::read` states it for three intervals:

| Interval | Condition on the footprints | The value | The same for |
|---|---|---|---|
| a warp phase of one warp | `State::quiescent`: no thread of another warp in the block phase, no lane of this warp in the warp phase, no other block ever (global cells) | `run.stable(buf, i, cp, bp, warp, wp)` | the lanes of the warp |
| a block phase of one block | `State::block_quiescent`: no thread of the block in the block phase, no other block ever (global cells) | `run.block_stable(buf, i, cp, bp)` | the threads of the block |
| the launch, for a global cell | `State::grid_quiescent`: no thread of the grid, ever | `run.grid().stable(buf, i)` | every thread of every block |

`run` belongs to one block; two blocks of one launch have the same `run.grid()`
(`Launch::other_block`). The first row is as old as the model. The other two were added on
2026-11-29, on the maintainer's decision that the model shall relate the values that threads
of different warps and blocks load from one cell, and accepted by the maintainer the same
day; they are the same statement for a coarser interval, and `gpu/tests/model/values/` holds
their tests (what verifies with them, what must not, and that they prove nothing false). The
kernel syntax uses all three: the third for buffers the kernel never stores to, and the
first two where a barrier or a collective depends on a value loaded from a buffer the kernel
also stores to or from a shared array (`rfcs/0002`, *Loaded values*).

### Which value

Since 2026-11-30 the model also says what a cell holds, for kernels without cluster
barriers (`rfcs/0005`). `run.at(buf, i, cp, bp)` is the memory when the block enters block
phase `bp`.

- **Loads.** A cell that nobody else can have stored to in the block phase
  (`State::undisturbed`) holds what the thread stored there last in this phase, or
  `run.at` of the phase.
- **The promise.** The kernel says, per block phase and cell, what the phase leaves there
  (`Protocol::next`; the default promises nothing). Every thread proves at `sync_threads`
  and at the end of the body that it keeps the promise for the cells of its own write
  footprint, with the value it leaves: its last store, or the old value
  (`Thread::keeps_promise`).
- **Phases.** A thread that has left a phase, and the host after the launch, get its
  `step`: a cell with one possible writer holds a promised value, a cell with none is
  unchanged (`Thread::left_phase`, `launch_v`).
- **The host.** `Device::mem`, `upload`, `download`. `launch_v` asks for the kernel's
  precondition only of runs that start from the device's contents, so a kernel can require
  a fact about the contents of a buffer ("the entries differ", "the row pointers increase"),
  and it returns the run, so the host knows what the kernel left.

`rfcs/0005` has the rule, why it holds, what stays an assumption, and the kernels that
check it (`gpu/tests/model/phase_memory/`).

On a grid of several blocks (`rfcs/0006`, since 2026-12-02) `run.at` is a block's own view:
the contents at the start of the launch with the stores of that block only. In the kernel
the view is memory, because a block that may access a global cell is alone with it.
`launch_grid_v` tells the host, for every block, that the view starts from the device's
contents, the `step` of every block phase, and that the device holds the last view in every
cell that no other block may store to (`block_ran`); a cell that no thread may write is as
it was. Its kernels are `gpu/tests/model/grid_memory/`.

Floats and tensor cores (`rfcs/0008`, since 2026-12-05). A cell holds 32 bits and a float
is kept as its bits. An operation of the device on floats (`f_add`, `f_mul`, `f_exp2`,
...) returns the value of an uninterpreted function of its operands: the model says which
operations were applied to which values in which order, not which number comes out. The
tensor-core multiply-accumulate gives every lane its four elements of D, each as one
uninterpreted function of its row of A, its column of B and its element of C, collected
from the registers of the lanes by the layout of PTX; a kernel declares what every lane
supplies (`Protocol::mma_inv`), as for a shuffle. This is the first of the two layers of
functional correctness (the output is that of a specification program over the same
operations); what the functions are as numbers is the second. Its kernels are
`gpu/tests/model/tensor_values/`.

In the kernel syntax (`rfcs/0007`, first stage since 2026-12-02) the author writes nothing
for this: where every store is an expression of loaded values, the expansion writes `next`
and the proofs, and `NAME::launch` gets a postcondition that says, for every store to a
buffer argument, what the cell holds afterwards in terms of the device before. A kernel
outside that stage is checked as before and its `launch` says why it has no postcondition.

## Rules that must keep holding

1. **Nothing generated is trusted.** An expansion uses only what a kernel author could have
   written by hand under the kernel profile (`--no-cheating --no-external-by-default`, kernel
   module `#[verus::untrusted]`, `#[forbid(unsafe_code)]`). A wrong inference can make a
   correct kernel fail to verify. It cannot make a racy kernel verify: a footprint that is too
   small fails at the access, one that is too large fails the race obligation, a wrong
   schedule or phase fails at the barrier. `gpu/tools/tamper.py` tries exactly that on real
   expansions and expects every attempt to be rejected by the model.
2. **Unsupported means rejected.** A construct the expansion does not handle is an error that
   names the missing capability. It is never dropped, and the program is never changed to
   make it fit. Making a footprint larger than necessary is allowed; that is precision, not
   meaning.
3. **The original is the reference.** Expected results of conformance cases come from running
   the pinned faial-subgroup, never from what someone thinks it would say. A disagreement is
   classified (our bug, its bug, intended difference with a reason) and recorded; a case is
   never edited to make a disagreement disappear.
4. **One run for host and device.** A launch is an ordinary call. Its precondition is the
   kernel's `requires`; no contract is written twice.
5. **Stay on the latest Verus.** This branch is rebased on upstream `main`. Changes to
   upstream files are kept small and listed below, so a rebase is cheap.

## Changes to upstream files

- Participation pass: `source/vir/src/{ast,ast_to_sst_crate,ast_to_sst_func,context,lib,well_formed}.rs`,
  `source/rust_verify/src/{attributes,automatic_derive,external,rust_to_vir,rust_to_vir_func}.rs`.
- Kernel syntax: `source/builtin_macros/src/syntax.rs` (one call before the items of a
  `verus!` block are rewritten), `source/builtin_macros/Cargo.toml`, `source/Cargo.toml`,
  `source/Cargo.lock`.
- The parser (`dependencies/syn`) is unchanged: `kernel fn` is recognised on the token stream.

## What a kernel can use today

See `rfcs/0002` for the syntax and `gpu/tests/kernels/CAPABILITIES.md` for the list that the
conformance suite enforces. In short: one-dimensional launches on one or several blocks;
`u32` buffers and shared arrays; `if`, an early exit at the top of the body, counted `for`
loops with or without a step, barrier-free `while` loops; `sync_threads`, `sync_warp` and the
warp collectives under uniform control; values loaded from buffers the kernel never stores
to, as indices, loop bounds and guards; values loaded from other buffers and from shared
arrays as guards and bounds of barriers and collectives.

## Not there yet

- A backend: verified kernels are not yet compiled to PTX by this tree (experiments exist).
- What a kernel computes, beyond the first stage of `rfcs/0007`: stores in loops, barrier
  loops (the rounds as lemmas, the author's `ensures` and proof), values carried in locals
  across barriers, an `ensures` written by the author, preconditions about the contents of
  buffers in the kernel syntax. In the model: values across warp barriers, cluster barriers.
- Values loaded from a buffer the kernel also stores to, or from a shared array, as
  indices and as conditions around accesses (the model can name them per phase; the kernel
  syntax does so only where a barrier or a collective depends on them).
- Typed buffers, floats as data with meaning, two- and three-dimensional launches.
- Kernel functions calling kernel functions; exits from inside loops; `while` loops around
  barriers; barrier loops nested in barrier loops of symbolic length.
- Clusters, tensor cores and float operations in the kernel syntax (the model has them).
- Atomics (waiting for a theory).
- A mechanised proof of the model against the WarpDRF semantics.
