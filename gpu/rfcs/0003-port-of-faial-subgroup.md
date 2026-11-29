# RFC 0003: porting faial-subgroup into Verus

Status: draft. The order "inference first, then the check" was agreed on 2026-11-29; the
technical choices below were made while the maintainer was away and are for review.

## Two steps

Checking a kernel has two steps.

1. **Inference.** From the body, work out which locations each thread may touch and in which
   phase, and which barriers and collectives every thread executes in which order.
2. **Check.** Decide whether two threads can touch the same location in the same phase, one
   of them writing.

Against the model in `gpu/lib/gpu.rs`, step 1 used to be written by hand (footprints,
schedules, phase invariants) and step 2 was left to Verus's default automation.

- **Step 1 is ported first.** The expansion of `kernel fn` infers what was written by hand.
  The model keeps checking it: every access must lie in the inferred footprint, every barrier
  must be the next event of the inferred schedule. So the ported inference is not trusted.
- **Step 2 is ported second**, as a proof method and not as a verdict: the expansion writes
  the proof of the model's race obligation the way Faial builds its query (one case per pair
  of accesses, flat arithmetic facts). Verus still checks that proof, so this is not trusted
  either. It is needed because Faial's queries are in a fragment its solver decides without
  help, while the model's obligation in general form is not: Verus switches non-linear
  arithmetic off by default, and strides and block offsets are non-linear.

## What maps to what

| faial-subgroup | What it does | In the port |
|---|---|---|
| C and WGSL front ends, pointer model (`inference/`, `imp/`; about 20,000 lines) | source to protocol | Not ported. `kernel fn` is the front end; Rust kernels have no pointer arithmetic or casts between views |
| Protocol (the MAP kernel) | accesses under conditions and loops, barriers | `infer.rs`: one *site* per access: buffer, index, the conditions on the path, the enclosing loop variables with their ranges |
| `wellformed.ml` | separates code with barriers from code without; case-splits conditionals around barriers | `infer.rs`: a branch or loop that encloses a barrier or collective must have a uniform guard; it becomes an event of the block or warp schedule |
| `aligned.ml` | rotates barrier loops so that one iteration is one phase | Not a transformation here. A phase is the number of barriers executed, so a site in a barrier loop has phase `base + iteration * barriers_per_iteration + offset`; the end of one iteration and the start of the next get the same number without rotating anything |
| `phasesplit.ml`, `locsplit.ml`, `flatacc.ml` | one fragment per phase and array, flattened to (condition, access) | Sites are already flat: each carries its phase expression and its buffer |
| `symbexp.ml`, `solve_drf.ml` | two-thread query per phase and array | Step 2: the generated proofs of `race_free` and `grid_free` |
| subgroup collection, uniformity, events | warp-level participation and warp phases | The participation pass (structure) plus the inferred warp schedule and warp phases |
| launch contracts, evidence | assumptions as files | Not needed: the contract is the kernel's `requires`, checked at the launch |

## The inference in one page

The body is walked once, in order, with a symbolic state:

- an **environment** mapping each local to a value over the parameters, the launch and the
  enclosing loop variables, or to *unknown* (a value read from memory, or a variable
  assigned inside a loop);
- the **path**: the conditions and loop ranges entered so far;
- the **counters**: block phase, warp phase and the positions in the block and warp
  schedules, as expressions over the enclosing barrier loops' variables.

At an access it records a site. At a barrier or collective it records a schedule event and
advances the counters. At a branch or loop that contains events it requires a uniform guard
and records the guard as an event. For a counted loop that contains events it first measures
how far one iteration advances each counter; inside the loop the counters are then
`at entry + (v - lo) * per_iteration`.

What is unknown is over-approximated, as in Faial: an unknown index means any cell of the
buffer; an unknown condition is dropped from the path. An unknown guard around a barrier is
an error.

## Capabilities

Each capability has cases under `gpu/tests/kernels/<capability>/`. Anything else is rejected
with an error naming what is missing.

| Capability | State |
|---|---|
| `block`: one block, no barrier | inference |
| `grid`: several blocks | inference; proof of the two-block obligation is step 2 |
| `barrier`: `sync_threads` in straight-line code, uniform branches, counted loops | inference |
| `warp`: `sync_warp`, collectives | inference |
| `nested-barrier-loops`: a barrier loop inside a barrier loop whose trip count is not a literal | rejected (non-linear phase numbers; see Open) |
| `stride`: counted loops with a step, multiplicative steps | rejected for now |
| `cluster`, `mma` | in the model, not in the syntax |
| early exit, `while` around a barrier, kernel functions calling kernel functions | rejected |
| atomics | not modelled |

## Open

1. **Integer phases or structural phases.** The model numbers phases by counting barriers.
   Faial identifies a phase by the values of the enclosing barrier loops' variables. With
   integers, a barrier loop nested in a barrier loop of symbolic length gives a product of
   two variables in the phase number. Either the proofs supply the needed uniqueness lemma,
   or the model changes to structural phases. The second touches the trusted model.
2. **Unknown values.** A fact about a value read from memory can only come from the host's
   contract (for example "the row pointers are increasing"). The syntax has no place for it
   yet.
3. **How the port is measured**: RFC 0004.
