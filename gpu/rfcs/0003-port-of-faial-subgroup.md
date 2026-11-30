# RFC 0003: porting faial-subgroup into Verus

Status: draft. The order "inference first, then the check" was agreed on 2026-11-29; the
technical choices below were made and implemented while the maintainer was away and are for
review. A first version of both steps exists; see *State*.

## Two steps

Checking a kernel has two steps.

1. **Inference.** From the body, work out which locations each thread may touch and in which
   phase, and which barriers and collectives every thread executes in which order.
2. **Check.** Decide whether two threads can touch the same location in the same phase, one
   of them writing.

Against the model in `gpu/lib/gpu.rs`, step 1 used to be written by hand (footprints,
schedules, phase invariants) and step 2 was left to Verus's default automation.

- **Step 1** is the expansion of `kernel fn` (`source/gpu_kernel/src/infer.rs`). The model
  keeps checking what it infers: every access must lie in the inferred footprint, every
  barrier must be the next event of the inferred schedule. So the ported inference is not
  trusted.
- **Step 2** is ported as a proof method, not as a verdict (`source/gpu_kernel/src/check.rs`):
  the expansion writes the proof of the model's race obligations the way Faial builds its
  queries. Verus checks that proof, so this is not trusted either.

## What maps to what

| faial-subgroup | What it does | In the port |
|---|---|---|
| C and WGSL front ends, pointer model (`inference/`, `imp/`; about 20,000 lines) | source to protocol | Not ported. `kernel fn` is the front end; Rust kernels have no pointer arithmetic or casts between views |
| Protocol (the MAP kernel) | accesses under conditions and loops, barriers | `infer.rs`: one *site* per access: buffer, index, the conditions on the path, the enclosing loop variables with their ranges |
| `wellformed.ml` | separates code with barriers from code without; case-splits conditionals around barriers | `infer.rs`: a branch or loop that encloses a barrier or collective must have a uniform guard; it becomes an event of the block or warp schedule |
| `aligned.ml` | rotates barrier loops so that one iteration is one phase | Not a transformation here. A phase is the number of barriers executed, so a site in a barrier loop has phase `at entry + (v - lo) * barriers per iteration + offset`; the end of one iteration and the start of the next get the same number without rotating anything |
| `phasesplit.ml`, `locsplit.ml`, `flatacc.ml` | one fragment per phase and array, flattened to (condition, access) | Sites are already flat: each carries its phase expression and its buffer |
| `symbexp.ml`, `solve_drf.ml` | one two-thread query per phase and array; the solver's default strategy | `check.rs`: one lemma per pair of accesses; products are handled by proofs, see below |
| `delinearize.ml` | rewrites a flattened index into a tuple | `check.rs`: the same idea as a checked proof ("indices are digit strings") |
| subgroup collection, uniformity, events | warp-level participation and warp phases | The participation pass (structure) plus the inferred warp schedule and warp phases |
| launch contracts, evidence | assumptions as files | Not needed: the contract is the kernel's `requires`, checked at the launch |

## The inference in one page

The body is walked once, in execution order, with a symbolic state:

- an **environment** mapping each local to a value over the parameters, the launch, the
  enclosing loop variables and loaded values that have a name (below), or to *unknown* (any
  other loaded value, a variable assigned inside a loop, anything the walk does not
  understand);
- the **path**: the conditions entered so far;
- the **counters**: block phase, warp phase and the positions in the block and warp
  schedules, as expressions over the variables of the enclosing barrier loops.

At an access it records a site. At a barrier or collective it records a schedule event and
advances the counters. At a branch or loop that contains events it requires a uniform guard
and records the guard as an event. For a counted loop that contains events it first measures,
on a copy, how far one iteration advances each counter; inside the loop the counters are then
`at entry + (v - lo) * per_iteration`, which is also the loop invariant it writes.

`if c { a } else { b }` as a value is known when `c`, `a` and `b` are.

A local that a counted loop advances by the same amount in every iteration (`base +=
block_dim();` once, at the top level of the body) is known inside the loop as `start + (v -
lo) * step`, and the expansion writes that as a loop invariant. `x & (2^k - 1)` is known as
`x % 2^k`; the kernel keeps its `&` and Verus's bit-vector solver is asked to confirm the
equality.

**Loaded values.** Faial models a load as an uninterpreted function of its index (per
array, and per number of stores to the array that precede the load in the program text), so
two threads that load one cell get one value. The port has the first half of that: a load
from a buffer parameter that the body never stores to is a value with a name, `Sym::Load`,
which prints as the model's `l.run.grid().stable(buffer, index)`: the value the cell has
for the whole launch. It can be an index, a loop bound, a condition and, when its cell is
the same for the block or the warp, the guard of a barrier or a collective. Nothing of this
is assumed. Where the protocol or a proof in the body mentions such a value, the body
proves at the load that the model's rule applies (`grid_quiescent`: no thread of the grid
may write the cell), with a lemma that the kernel's write footprint does not contain the
buffer, and the launch contract asks for the buffer to be global. The walk runs twice for
that: once to find out which loaded values the result mentions, once to write the proofs at
their loads.

The second half, Faial's count of preceding stores, has a counterpart where it is needed
for participation. A buffer the body also stores to, and a shared array, have no value for
the whole launch, but the model names the value a cell has while a block is in one block
phase (`run.block_stable`) and while a warp is in one warp phase (`run.stable`). Where a
barrier or a collective depends on a value loaded from such a buffer (it occurs in the block
or warp schedule: a guard, a loop bound), the load gets that name (`Sym::BlockLoad`,
`Sym::WarpLoad`), and the body proves at the load that no store can fall on the cell in that
interval (`block_quiescent`, `quiescent`). Which of the two names:

- the block phase, if the block schedule mentions the value (the whole block must agree);
- otherwise the block phase too, unless the body has a store to that buffer with the same
  block-phase expression and another warp-phase expression: then a warp barrier is what
  separates the store from the load, only the warp phase can be free of stores, and the warp
  is all that has to agree (WarpDRF, Figure 4).

This choice is syntactic and decides only what is to be proved. It needs one more walk, the
first of three, in which every such load has the name of its block phase and which shows
what the schedules mention. A value loaded from such a buffer that no barrier and no
collective depends on stays unknown: naming it would oblige the kernel to prove something at
the load that it may not be able to prove and did not need (`y[i] = table[y[i]]`). Faial's
count and the port's phases are different keys for the same thing, so the comparison of the
two protocols treats such a value as unknown on both sides (RFC 0004).

**The warp size.** The port is for CUDA: a warp is 32 threads, `threadIdx.x / 32` (the last
warp of a block may have fewer). The reference's `--subgroup-size=N` for other sizes is not
ported, by the maintainer's decision of 2026-11-29; the suite runs the reference with
`--subgroup-size=32`.

What is unknown is over-approximated, as in Faial: an unknown index means any cell of the
buffer; an unknown condition is dropped from the path. An unknown or thread-dependent guard
around a barrier is an error at the guard.

Integers are mathematical: Verus proves that executable arithmetic does not overflow, so an
executable expression and the same expression over `int` have the same value. Operations
that wrap are explicit (`wrapping_add`).

## The check in one page

For every store `A` and every access `B` to the same buffer there is a lemma

```
proof fn race_A_B(&self, l, t1, t2, <loop variables of A>, <loop variables of B>)
    requires <A's conditions for thread t1>, <B's conditions for thread t2>,
             the two indices are equal, the two phases are concurrent
    ensures false
```

and the same between two blocks (`grid_A_B`, without phases, for buffers that are not shared
arrays). `race_free` and `grid_free` follow from the lemmas of all pairs. Two stores share
one lemma for both orders of the threads.

When the conditions of a pair multiply or divide two unknowns, Verus's default solver mode
is not enough: it does not reason about products. Two things are done:

- **Indices as digit strings.** `blockIdx.x * blockDim.x + threadIdx.x`, `row * stride +
  col`, `lo + k * step` are numbers in a mixed radix whose digits the launch or a loop
  bounds. The expansion looks for a radix made of values both threads share (`blockDim.x`,
  `gridDim.x`, parameters), splits both indices by it, shows each remainder is a digit string
  below the radix, and concludes that quotients and digits are equal, by two small lemmas
  that are proved once per kernel (`radix__`: quotient and remainder are unique; `digit__`:
  a digit followed by a digit string is a digit string). The bounds of the digits are taken
  from what is known without arithmetic: `threadIdx.x < blockDim.x`, `blockIdx.x <
  gridDim.x`, loop ranges, conditions on the path.
- **Non-linear arithmetic for the rest.** The final step of such a lemma is given to the
  solver with non-linear arithmetic on, over the flat facts of the query plus the equalities
  just derived.

The body has the same difficulty in a smaller form. Verus's default mode recognises a
product `a * b` only as another `a * b`; the footprint prints the factors in the order of the
inference, and a kernel that computes `block_idx() * block_dim()` has them in the other.
Whether the solver still saw the two as equal depended on the rest of the kernel (found with
`loads/staged_flag_barrier.rs`: a store earlier in the body made the access after it fail).
Before every access and every uniform guard whose protocol value contains a product of two
unknowns, the body now states that the two orders are equal.

Faial itself leaves products to its solver's default strategy for bounded non-linear integer
problems, which Verus's single solver context cannot use. On the grid-stride loop the raw
non-linear query ran out of resources after 47 seconds; with the digit proof the kernel
verifies in under two.

A lemma that fails is a potential race. It is reported at the store with both accesses named.

## State

Measured on 2026-11-29 by `gpu/tools/conform.py check` against faial-subgroup `3b41f9c1`
(RFC 0004: its `faial-drf` and its `faial-sync`), on the 87 cases of `gpu/tests/kernels`
(19 written after the reference's own examples, 32 covering items of the paper's benchmark;
`BENCHMARK.md`):

- **Protocols.** On every case for which both sides produce a protocol (73 cases, 181
  concrete launches, 8,887 access events) the port's sites give exactly the events of the
  reference's protocol.
- **Verdicts.** 77 agree. 6 differ and are classified in `DISAGREEMENTS.md`: two about
  stores of the same literal (the reference takes them as harmless; the model, like
  Condition 1 as the paper states it, does not: intended, by the maintainer's decision);
  one where the reference accepts the paper's Figure 5 (a reduction in loops whose bounds
  depend on the lane) and the port rejects it; two where the reference rejects a warp
  operation under a guard loaded from memory and the port accepts it (one of them is the
  paper's Figure 4); one where a warp barrier orders a store before a guard of a block
  barrier in a block of one warp, which the reference accepts and the port cannot show. The
  first four classifications are confirmed, the last two are proposals. 4 are constructs the
  port rejects by name.

The comparison has already paid for itself: on `faial/racy_mutation` the verdicts agreed
and the events did not; the port had lost a branch condition (a literal assigned in a branch
has no type of its own, and merging it with the declared type forgot the value). It is fixed
and has a unit test. It also corrected the record once: two cases first listed as "the
reference does not check participation at the block barrier" agree with the reference's
`faial-sync`, which had not been run.

Capabilities: `gpu/tests/kernels/CAPABILITIES.md`.

## Open

1. **Integer phases or structural phases.** The model numbers phases by counting barriers.
   Faial identifies a phase by the values of the enclosing barrier loops' variables. With
   integers, a barrier loop nested in a barrier loop of symbolic length gives a product of
   two variables in the phase number and in the schedule positions; the port rejects that
   shape (`nested-barrier-loops`). Supporting it means either proofs about such products
   everywhere a phase is used, or structural phases in the model. The second touches the
   trusted model.
2. **Loaded values.** Decided on 2026-11-29: the model is to relate the values that threads
   of different warps and blocks load from one cell, and the syntax is to use it. Done for
   buffers the kernel never stores to (above; the model's two new statements are described
   in `gpu/DESIGN.md`; the maintainer accepted them on 2026-11-29), and, where a barrier or
   a collective depends on the value, for buffers the kernel also stores to and for shared
   arrays (above; no change of the model). Still open:
   - such a value where nothing but an index or a condition around accesses depends on it:
     it is unknown, where Faial has its count of preceding stores;
   - a block of one warp in which a warp barrier orders a store before a guard of a block
     barrier (`DISAGREEMENTS.md`, KL13);
   - facts about the contents of memory in a launch contract ("the entries of the page
     table differ", "the row pointers increase"): nothing connects what the host knows
     about a buffer with what a thread loads from it. This is the other half of launch
     postconditions.
3. **Stores of the same value.** The reference does not count two stores of one literal as a
   conflict; the model does. Decided on 2026-11-29: the model keeps Condition 1 as the paper
   states it, and the difference is intended (`DISAGREEMENTS.md`, KG2 and KF2).
4. **The digit proofs are a heuristic for finding a proof**, like Faial's delinearisation
   strategies. When they find none and the solver's non-linear mode fails, a race-free kernel
   is reported as racy. The kernel author can then help with a `proof { }` block, but there
   is no way yet to supply a hint to a race lemma itself.
