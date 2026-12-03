# RFC 0002: kernel syntax

Status: implemented. Decided by the maintainer on 2026-11-29: the kernel syntax stays an
expansion in the `verus!` macro (*Macro or compiler mode* below, with what would reopen the
question), and every buffer parameter is a global buffer. Everything else under *Surface* is
open to change.

## Surface

```rust
kernel fn NAME(PARAMS)
    requires CLAUSES        // optional: the launch contract
{
    BODY
}
```

**Parameters.** Scalars (`u32`, `u64`, `usize`, `bool`, ...) are passed by value. A device
buffer is `&Buf` (cells are `u32`). A buffer parameter is a global buffer (`Device::alloc`),
as a pointer argument of a CUDA kernel is, and distinct buffer parameters are distinct
buffers; both are part of the launch contract and are checked at the launch, not assumed.
The kernel's shared arrays are its own (`shared_buf`, below).

**The launch contract.** `requires` is a Verus specification over the parameters and the
launch: `block_dim()`, `grid_dim()`, `block_idx()`. It must hold for every block. A kernel
that is only correct on one block says `grid_dim() == 1`. There is no `ensures` yet.

**Body.** Rust statements, per thread:

| Construct | Meaning |
|---|---|
| `thread_idx()`, `block_idx()`, `block_dim()`, `grid_dim()` | `threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x` |
| `b[i]` | load from buffer `b`. The value is one the expansion can reason with if `b` is a parameter that the kernel never stores to, and wherever a barrier or a collective depends on it (see *Loaded values*) |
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

**Loaded values.** A value loaded from a buffer parameter that the kernel never stores to
may decide where the kernel stores, how often a loop runs, and whether a barrier is
executed:

```rust
let base = hdr[0];                       // the same in every thread of the launch
out[base + block_idx() * block_dim() + thread_idx()] = 1;
if flag[0] > 0 { sync_threads(); }       // all threads of the block, or none
for i in 0..len[0] { ..; sync_threads(); }
if mode[thread_idx() / 32] == 1 { v = shfl_xor(v, 1); }   // the same in every lane of a warp
```

Nobody writes such a cell during the launch, so all threads that load it get one value; that
is the model's rule for a location nobody may write (`Buf::read`, `grid_quiescent`), and the
expansion proves at each such load that the rule applies. What is known is that two loads of
one cell agree, not what the cell holds: `out[table[block_idx()] * 16 + thread_idx()]` is
race free only if the entries of `table` differ, and a kernel cannot require that yet.

A buffer the kernel also stores to, and a shared array, have no value for the whole launch.
Where a barrier or a collective depends on a value loaded from one (the guard of a branch or
the bound of a loop around it), the expansion uses the value the cell has in the interval in
which the group loads it:

```rust
if thread_idx() == 0 { s[0] = cfg[block_idx()]; }   // s: a shared array
sync_threads();
if s[0] > 0 { sync_threads(); }          // the value of s[0] in this block phase

let r = g[0];                            // the value of g[0] in this warp phase
if r == 0 { sync_warp(); if thread_idx() == 0 { g[0] = 1; } }   // WarpDRF, Figure 4
```

- **The block phase** (the model's `run.block_stable`): every thread of the block gets the
  same value, and the expansion proves at the load that no thread can store to the cell
  while the block is between the same two barriers (`block_quiescent`; for a global buffer
  also: no other block stores to it at all).
- **The warp phase** (`run.stable`): every lane of the warp gets the same value. It is used
  when only warp operations depend on the value and the kernel stores to that buffer in the
  same block phase on the other side of a warp barrier (the second example). The proof at the
  load is then that no lane of the warp stores to the cell in the same warp phase, and no
  thread of another warp in the same block phase (`quiescent`).

The choice between the two is made from the syntax and decides only what has to be proved;
Verus and the model check the proof, and a kernel whose store can fall on the cell is
rejected at the load. Everywhere else a value loaded from such a buffer is not known, as
before: an index that depends on it is any cell, and a condition on it does not narrow the
footprint. One kernel is known to be rejected although its threads agree: a block of one warp
in which a warp barrier, not a block barrier, orders the store before a guard of
`sync_threads` (`loads/warp_ordered_block_guard.rs`, listed in `DISAGREEMENTS.md`).

**Host.** Every kernel gets `NAME::launch(dev, grid_dim, block_dim, ARGS..)`. Its
precondition is the kernel's `requires` for every block of that launch, plus: the launch
shape is legal, and every buffer argument belongs to `dev`, is a global buffer (`dev.alloc`)
and differs from the others. Shared arrays are allocated by the launch. A host function that
passes on a buffer it was given therefore carries two facts per buffer in its own
`requires`: `dev.allocated().contains(x.id())` and `!x.shared()`
(`gpu/examples/engine_slice.rs`).

**What the launch says afterwards** (RFC 0007). Where every store of the kernel is an
expression of loaded values, `NAME::launch` has a postcondition: for every store to a buffer
argument `BUF`, and every block `b__` and thread `t__` that stores, the cell holds afterwards
the stored expression with every load followed back to the device as it was before the
launch. `NAME::BUF_cell(b, t)` names the cell of thread `t` of block `b`; it is always true,
and a host asserts it to ask the postcondition about that cell:

```rust
rotate::launch(&mut dev, 2, 2, &x, &out);
assert(rotate::out_cell(1, 1));          // block 1, thread 1
let b = dev.download(&out, 3);           // known: x[2] as uploaded
```

The author writes nothing for it. A kernel that is outside this (a store in a loop, a
barrier under a condition, a warp barrier, a stored value the inference does not follow)
is checked as before; its `launch` has no such clause and its documentation says why.

The `launch` of every kernel says that a buffer argument the kernel has no store to holds
what it held, and that of a followed kernel says the same of every cell that no thread
stores to. A host can therefore launch one kernel on what another left
(`gpu/tests/kernels/values/chained.rs`).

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
- For a kernel whose values are followed (RFC 0007): per store `val_N` (what it stores, as a
  function of the storing thread) and `alone_N` (its thread is the only writer of the cell
  in the block phase); `Protocol::next` and `last_phase`; in the body, before every block
  barrier and at the end, the proof that the thread leaves what `next` promises; per store
  to a buffer argument `BUF_cell` and the lemma `BUF_holds` (the cell on the device after the
  launch, for one block); and the postcondition of `launch`, proved from those lemmas.

All of it is derived by the port of RFC 0003 and by `values.rs`. Nothing in it is trusted
(DESIGN rule 1).

## Diagnostics

Generated code carries the source position of the construct it was generated for:

- a failed bounds or footprint obligation is reported at the access;
- a race is reported at the store, naming both accesses and the buffer: "data race: the
  store at line 23 and the load at line 27 can touch the same cell of `y` from two threads
  in the same phase" (or "between blocks: ... and no barrier orders two blocks");
- a guard that is not uniform is reported at the condition, a rejected construct at the
  construct, with the capability's name;
- a guard that depends on a loaded value which a store can change is reported at the load:
  "a barrier or a warp collective depends on the value loaded from `flag` here, so every
  thread of the block must get the same value; that needs that no thread can store to this
  cell while the block is between the same two barriers, which could not be shown";
- a host call that does not meet the launch contract is reported at the call, with the
  clause: "launch of `fill`: the kernel requires `block_dim() <= y.len()`, and this launch
  does not establish it for every block", "`x` and `y` must be distinct buffers", "the
  buffer `y` does not belong to this device", "`flag` must be a global buffer
  (`Device::alloc`), not a shared array".

## Macro or compiler mode

The two ways to give Verus a kernel syntax:

- **Expansion in `verus!`** (what exists). `kernel fn` is rewritten, before the compiler
  sees it, into ordinary Verus items against the model.
- **A compiler mode.** `kernel fn` reaches the compiler as a function with a mode of its
  own; the inference runs after type checking, on resolved code, and the compiler generates
  the obligations.

| | Expansion in `verus!` | Compiler mode |
|---|---|---|
| Is the inference trusted? | No. Its output is Verus source that Verus checks against the model, and it can be printed (`gpu-kernel expand`) and tampered with as a test (`tamper.py`) | Yes, unless the mode also writes its result out as items for Verus to check, which is the expansion again, built from another representation |
| Change to upstream files | one call in `builtin_macros`; the parser fork is untouched | new syntax in the parser fork, a mode through `rust_verify` and `vir`, new verification conditions: files that upstream changes every week |
| Rebase on a new Verus | nothing to do (three rebases so far; the one call never conflicted, also when upstream changed the macro crate around it) | the cost of the participation pass (11 upstream files; the second rebase conflicted in two of them), several times over |
| Types and names | sees syntax only: the type of a parameter from its declaration, of a literal by unification; a name is whatever it is spelled | resolved names and types: user types, constants, generic code |
| Calls to other functions | not understood yet. Kernel functions of the same `verus!` block can be inlined or summarised by the expansion; functions from elsewhere stay unknown values | summaries across modules and crates |
| Diagnostics | at the source position of the construct, with the wording of the expansion (done) | the compiler's own machinery |
| A backend (PTX) | needs the compiler either way; the body the expansion writes is ordinary Rust that calls the model's operations | the same |

Decided on 2026-11-29, as recommended here: **stay with the expansion.** The property this
project stands on is rule 1 of the design, "nothing generated is trusted", and the expansion
has it by construction; the conformance suite and the tampering check are built on being
able to read and edit what was generated. The second rule that decides is "stay on the
latest Verus": the expansion costs nothing at a rebase. What the expansion cannot see has
not been a limit yet: what was needed so far (integer types, literals, loop shapes, loaded
values) is syntax, and Verus checks the generated code with full type information
afterwards, so a wrong guess of the expansion is a verification error, never a wrong
verdict.

What would reopen the question:

1. kernels that call helper functions defined in other crates, or generic kernel code,
   become a requirement (summaries need resolved calls);
2. buffers of user-defined element types whose layout the expansion has to know;
3. a backend that needs kernel bodies in a compiler representation anyway.

Even then the mode should produce checkable items (the first row of the table). The division
that already exists stays: what only a whole-program view can see is a *check* in the
compiler (the participation pass); what can be derived and then checked is *generated* by
the expansion.

## Open

- The fact `!x.shared()` that host functions carry for every buffer they pass on exists
  because the model has one type for global buffers and shared arrays. In the kernel syntax
  a host never holds a shared array (the launch allocates them), so a type of its own for
  them in the model would make the fact disappear. That is a change to the trusted model.
- Facts about the contents of memory in a kernel's `requires` ("the entries of `table`
  differ", "the row pointers are increasing and stay below `nnz`"), and with them `ensures`.
  The model cannot connect a buffer's contents on the host with what a thread loads yet.
- The spelling of a launch. `NAME::launch(dev, g, b, args)` is what exists; a CUDA-like
  `launch NAME<<<g, b>>>(args)` is possible on the token stream.
- Names. `sync_threads`, `shfl`, `reduce_sum`, `shared_buf`, `step_by` were chosen to read
  like Rust; CUDA's own names are an option.
- Typed buffers (`Buf<f32>`), two- and three-dimensional launches.
- Kernel functions that call kernel functions (needs summaries).
- `ensures` on a kernel: what the host may rely on after a launch.
