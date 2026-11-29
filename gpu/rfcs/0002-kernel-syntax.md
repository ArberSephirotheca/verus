# RFC 0002: kernel syntax

Status: draft, written and implemented while the maintainer was away. The choice between
"expansion in the `verus!` macro" and "a new function mode inside the compiler" was put to
the maintainer and not answered; this RFC goes ahead with the first and says what would have
to change for the second. Everything under *Surface* is open to change.

## Surface

```rust
kernel fn NAME(PARAMS)
    requires CLAUSES        // optional: the launch contract
{
    BODY
}
```

**Parameters.** Scalars (`u32`, `u64`, `usize`, `bool`, ...) are passed by value. A device
buffer is `&Buf` (cells are `u32`). Distinct buffer parameters must be distinct buffers; this
is part of the launch contract and is checked at the launch, not assumed.

**The launch contract.** `requires` is a Verus specification over the parameters and the
launch: `block_dim()`, `grid_dim()`, `block_idx()`. It must hold for every block. A kernel
that is only correct on one block says `grid_dim() == 1`. There is no `ensures` yet.

**Body.** Rust statements, per thread:

| Construct | Meaning |
|---|---|
| `thread_idx()`, `block_idx()`, `block_dim()`, `grid_dim()` | `threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x` |
| `b[i]` | load from buffer `b` |
| `b[i] = e;` | store |
| `let s = shared_buf(N);` | `__shared__` array of `N` cells, one instance per block (top of the body only) |
| `sync_threads();` | `__syncthreads()` |
| `sync_warp();` | `__syncwarp()` (full mask) |
| `shfl(v, src)`, `shfl_xor(v, mask)`, `reduce_sum(v)` | warp collectives (full mask) |
| `if c { } else { }` | branch |
| `if c { ..; return; }` at the top of the body | early exit: the rest runs when `c` is false |
| `for v in lo..hi { }` | counted loop, step 1 |
| `for v in (lo..hi).step_by(s) { }` | counted loop with a step: `for (v = lo; v < hi; v += s)`. `s` has the type of the bounds and must be positive |
| `while c invariant .. decreases .. { }` | general loop; it may not contain a barrier or a collective |
| `while x > 0 { ..; x = x / 2; }` | a loop over a local that starts at a literal, is compared with a literal and advanced by a literal: the values are known, so it may contain barriers and collectives (the shuffle reduction). No `decreases` is needed |
| `let`, assignment, arithmetic, `proof { }`, `assert(..)` | as in Verus |

Inside `proof { }`, `assert`, and loop invariants, the launch queries are values: a kernel
author can write `assert(thread_idx() * stride + stride <= block_dim() * stride) by
(nonlinear_arith) requires thread_idx() < block_dim();` to help Verus with a bound.

A branch or counted loop that contains a barrier or a collective must have a guard that is
uniform at that level: the same in every thread of the block (for `sync_threads`) or in every
lane of the warp (for the warp operations). Nothing is annotated: the expansion works out the
level, declares the guard to the model, and the model and the participation pass check it.

**Host.** Every kernel gets `NAME::launch(dev, grid_dim, block_dim, ARGS..)`. Its
precondition is the kernel's `requires` for every block of that launch, plus: the launch
shape is legal, the buffers belong to `dev`, the buffer arguments are distinct. Shared arrays
are allocated by the launch.

**What a kernel file needs.** `use crate::gpu::*; use vstd::prelude::*;` (the expansion
names the model's items without a path), and to be checked under the kernel profile
(`gpu/tools/harness.py`).

## What a kernel expands to

Ordinary Verus items in the encoding of `gpu/lib/gpu.rs` (`gpu-kernel expand FILE.rs`
prints them):

- `struct NAME<'a>` with one field per parameter and per shared array. It is always public:
  it implements the model's public traits with open specifications.
- `NAME::contract`: the `requires` as a specification function of the launch and the
  arguments.
- Footprints: for every access a pair of specification functions, `wr_N` / `rd_N` (the
  cells) and `wr_N_at` / `rd_N_at` (the conditions: loop ranges and the path), and
  `Protocol::wr` / `rd` as their disjunction.
- Schedules: `bsched` / `wsched` and the event at each position.
- The race proofs: a lemma per pair of accesses (`race_A_B`, `grid_A_B`), and
  `Protocol::race_free`, `GridProtocol::grid_free` proved from them.
- `Kernel::body`: the body, with every access turned into a model call (preceded by an
  assertion that tells the model which loop iteration it is in), every uniform guard
  declared, and every counted loop turned into a `while` loop with its invariants.
- `NAME::launch`.

All of it is derived by the port of RFC 0003. Nothing in it is trusted (DESIGN rule 1).

## Diagnostics

Generated code carries the source position of the construct it was generated for:

- a failed bounds or footprint obligation is reported at the access;
- a race is reported at the store, naming both accesses and the buffer: "data race: the
  store at line 23 and the load at line 27 can touch the same cell of `y` from two threads
  in the same phase" (or "between blocks: ... and no barrier orders two blocks");
- a guard that is not uniform is reported at the condition, a rejected construct at the
  construct, with the capability's name;
- a host call that does not meet the launch contract is reported at the call, with the
  clause: "launch of `fill`: the kernel requires `block_dim() <= y.len()`, and this launch
  does not establish it for every block", "`x` and `y` must be distinct buffers", "the
  buffer `y` does not belong to this device".

## Why an expansion in `verus!`

- The result is ordinary Verus code, checked by the unmodified pipeline plus the
  participation pass. A mistake in the expansion cannot make a racy kernel pass.
- The change to upstream files is one call in `builtin_macros`. `kernel` is recognised on the
  token stream (`kernel fn NAME` becomes a function with a marked name, which the expansion
  picks up after parsing), so the parser fork (`dependencies/syn`) is not touched. Rebasing
  on a new Verus stays cheap.
- The expansion can be printed and read.

What it costs: the expansion sees syntax, not types. It knows the type of a parameter from
its declaration and nothing about user-defined functions, so a call to one is a value it
knows nothing about, and a kernel cannot call another kernel function yet.

**The alternative** is a `kernel` function mode handled after type checking, in the
compiler: inference on typed, resolved code, obligations generated directly. It would lift
the limits above and cost a much larger change to upstream files, to be redone at every
rebase, and it would put the inference into the trusted compiler unless it also emitted
checkable items.

## Open

- The spelling of a launch. `NAME::launch(dev, g, b, args)` is what exists; a CUDA-like
  `launch NAME<<<g, b>>>(args)` is possible on the token stream.
- Names. `sync_threads`, `shfl`, `reduce_sum`, `shared_buf`, `step_by` were chosen to read
  like Rust; CUDA's own names are an option.
- Typed buffers (`Buf<f32>`), two- and three-dimensional launches.
- Kernel functions that call kernel functions (needs summaries).
- `ensures` on a kernel: what the host may rely on after a launch.
