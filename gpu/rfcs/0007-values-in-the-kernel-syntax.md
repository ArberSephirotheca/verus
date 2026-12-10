# RFC 0007: what a kernel computes, in the kernel syntax

Status: the design is accepted by the maintainer (2026-12-02), with the three choices at the
end decided. It builds on RFC 0006 (a launch of several blocks that tells the host what the
kernel left), because the kernel syntax launches every kernel on a grid. The target written
by hand is `gpu/tests/model/grid_memory/gt1_expansion_target_rotate.rs`. What of it is in the
expansion (`source/gpu_kernel`) is said under *State*.

## The question

The model can say what a kernel computes (RFC 0005), in terms that a kernel written by hand
against the model spells out: the footprints `wr` and `rd`, the schedules, the race proof,
and, for values, the promise `next` of every block phase, with proofs in the body. In the
kernel syntax the author writes none of the first group: the expansion infers them from the
body. This RFC is about the second group: what the author has to write so that the host
knows what the kernel computed.

The answer proposed: nothing where a stored value is an expression of loaded values, an
invariant where a value is carried in a local across barriers (as for any loop in Verus),
and a lemma where the result is a fact about many phases together.

## Three kinds of kernel

**A. Every store is an expression of loads.**

```rust
kernel fn rotate(x: &Buf, out: &Buf)
    requires
        block_dim() <= 64,
        grid_dim() * block_dim() <= x.len(),
        grid_dim() * block_dim() <= out.len(),
        grid_dim() * block_dim() <= u32::MAX,
{
    let s = shared_buf(64);
    let base = block_idx() * block_dim();
    s[thread_idx()] = x[base + thread_idx()];
    sync_threads();
    out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}
```

The author writes this and no more. The launch function that the expansion writes gets a
postcondition, one clause per store to a buffer argument: for every block b and thread t,

    out[b * block_dim + t] == x[b * block_dim + (t + 1) % block_dim]        (x as before the launch)

which is the right-hand side of the last assignment with every load followed back, through
the store of an earlier phase that it reads, to the buffers as they were before the launch.
A host:

```rust
dev.upload(&x, 0, 10);  // .. 11, 12, 13
rotate::launch(&mut dev, 2, 2, &x, &out);
assert(rotate::out_cell(0, 0));  // block 0, thread 0
let a = dev.download(&out, 0);
assert(a == 11);
```

`rotate::out_cell(b, t)` is a name for the cell of `out` that thread `t` of block `b` stores
to. It is always true; asserting it is how a host asks the postcondition about that cell (the
clause is a statement about every block and thread, and the solver needs to be told which).

An `ensures` on the kernel is optional: a clause the author prefers to the derived one (in
other words, for all cells instead of per block and thread), which the launch function then
has to prove from the derived one.

**B. A barrier loop whose stores are expressions of the loads of the same round** (a tree
reduction: `s[t] = s[t] + s[t + stride]`, barrier, halve the stride).

Nothing to write in the kernel: the promise of a round is again the right-hand side, in
terms of the memory at the start of the round. But what the rounds add up to is not an
expression: it is an induction. The author writes the `ensures` and a lemma that proves it
from the rounds; the expansion supplies the rounds as lemmas ("after round r, `s[i]` is
`s[i] + s[i + stride]` of before"). `gpu/tests/model/phase_memory/p2_reduction.rs` and
`gpu/tests/model/grid_memory/gp4_rounds_per_block.rs` show such lemmas by hand: 40 and 20 lines,
no thread in them.

**C. A value carried in a local across barriers** (flash attention keeps the running
maximum, the running sum and the output rows in registers over the loop on the key-value
tiles).

The value of the local at the head of an iteration is not an expression of loads of that
iteration. The author writes a loop invariant that says what it is, as for any loop in
Verus. For that a specification has to be able to name memory at a phase. Proposed:
`x[i]` in a specification is the cell as every thread of the launch loads it (a buffer
nobody stores to); `entry(s)[i]` is the cell at the entry of the current block phase;
`old(x)[i]`, in `ensures`, is the cell before the launch.

## What the expansion writes

In the target, the parts that are new have a shape that does not depend on the kernel:

| Part | Per | What |
|---|---|---|
| a value function | store | the right-hand side as a function of the storing thread, every load named by the memory it reads |
| `next` | store | "a cell this store may write holds the store's value" |
| `last_phase` | kernel | the number of barriers, as the schedule has it |
| a lemma "alone" | store | the storing thread is the only writer of the cell in the block phase, from the kernel's race proof |
| a proof in the body | barrier, and the end | the thread keeps the promise: a cell it may write is written by no other thread in the phase, so the promise is that of its own store |
| a proof in the body | load from a cell stored to in the phase before | who stored to it, then `left_phase` |
| a lemma for the cell | store to a buffer argument in the last phase | the cell on the device after the launch in terms of the device before |
| the postcondition of `launch` | kernel | the cell lemmas, for every block and thread |

None of it is trusted: a wrong value function fails the proof in the body, a wrong cell
lemma or postcondition fails its own proof (`gt2`).

## What the first version does not do, and says so

A kernel is followed if all of this holds; otherwise it keeps the launch function it had,
without a postcondition, and the documentation of its `launch` says which point failed.

- The number of block barriers is a constant: no barrier under a condition or in a loop.
- No warp barrier (the model's rule is silent about a cell that two lanes of a warp store to
  on the two sides of one).
- At most one store to a buffer in a block phase (one store in all, for a buffer argument).
- A store in a loop (second stage): the loop is one plain `for v in lo..hi` with known
  bounds and without barriers or collectives, not nested in another, and the index of the
  store is `c * v + e` with a constant `c` that is not zero, so that two iterations store
  to two cells. A load in such a loop from a buffer that the loop stores to has no name
  (it may return what another iteration stored).
- The index and the condition of a store do not depend on a loaded value.
- The stored value is one the inference follows: built from loads, the launch, the thread
  and the parameters by the operations it knows. A local assigned in a loop is not; a load
  from a buffer after the thread's own store to it in the same block phase is not (it may
  return that store).
- For the postcondition: a loaded cell is followed back to the last store to its buffer in
  an earlier block phase (through any number of phases in which nobody stores to the
  buffer), and the thread that stored is found if the index of that store is
  `e + thread_idx()`. A load from a shared array that no store precedes has no value to
  follow back to, and a load is not yet followed back to a store in a loop (which iteration
  of which thread stored to the cell is not worked out).

Also not yet: an `ensures` written by the author (it is not accepted on a kernel); kinds B
and C; for a store in a loop, that the cells no iteration stores to hold what they held.

What every kernel gets, followed or not: its `launch` says that a buffer argument the kernel
has no store to holds what it held. So a host can chain launches: what it knows about an
input is still known after a launch that only loads from it. (For this every kernel declares
the number of block barriers its threads execute, `last_phase`, also where that is not a
constant, and is launched with `launch_grid_v`.) A followed kernel's `launch` says in
addition that a cell of a buffer it stores to which no thread stores to holds what it held.

## Order

1. Kind A, with the launch postcondition (after RFC 0006 is in the model).
2. Stores in loops without barriers (a cell per iteration).
3. Kind B: the rounds as lemmas, `ensures` with the author's proof.
4. Kind C: the names for memory in specifications; cells of type `f32` and of the 16-bit
   types come with it, because the kernel that needs kind C is flash attention.

## Kinds B and C: what the author writes (decided 2026-12-05)

The first two stages need nothing from the author. Kinds B and C do. How it is written was
a choice for the maintainer, who accepted the three points below on 2026-12-05. Points 1
and 2 (kind B) are in the expansion since 2026-12-09, point 3 (kind C) since 2026-12-10
(see State).
On the two examples that the model's suite has by hand (`gpu/tests/model/phase_memory/p2_reduction.rs`, a tree reduction;
`gpu/tests/model/grid_memory/gp4_rounds_per_block.rs`, a number of rounds loaded from
memory):

```rust
kernel fn sum8(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1, block_dim() == 8, 8 <= x.len(), 1 <= out.len(),
    ensures
        out[0] == tree8(|i: int| old(x)[i]) by {
            // the author's proof that the rounds add up to this
        }
{
    let s = shared_buf(8);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    for r in 0..3 {
        let stride = 4 >> r;
        if thread_idx() < stride {
            s[thread_idx()] = s[thread_idx()].wrapping_add(s[thread_idx() + stride]);
        }
        sync_threads();
    }
    if thread_idx() == 0 {
        out[0] = s[0];
    }
}
```

1. **`ensures` on a kernel is a statement about one block**: what the block's cells hold
   after its last phase (`out[e]`), in terms of the buffers before the launch (`old(x)[e]`)
   and of the launch (`block_idx()`, ...). The `launch` then says it of every block.
2. **Its proof, where the solver does not find it, follows the clause in `by { }`.** In it,
   `at(buf, p)[i]` is the cell when the block enters block phase `p`, and the facts of the
   stores are in scope as statements about every thread and iteration: for the store in the
   loop above, "for r in 0..3 and t < stride(r): `at(s, r + 2)[t]` is `at(s, r + 1)[t]` plus
   `at(s, r + 1)[t + stride(r)]`", and "a cell that no thread stores to in phase p is the
   same in `at(buf, p + 1)` and `at(buf, p)`". The author adds what an induction needs
   (helper lemmas over `at`). The alternative is a separate proof function with a signature
   the expansion dictates; `by` keeps the claim and its proof in one place.
3. **A value kept in a local across barriers (kind C) is named by a loop invariant of the
   form `local == e`**, where `e` may use `entry(buf)[i]` and `old(buf)[i]`. Verus checks the
   invariant like any other; the inference takes `e` as what the local holds at the head of
   an iteration, and from there on follows it as in kind A. Nothing is written at the store.

What the expansion has to learn for it: block phases that depend on a loop variable in the
promise and in the proofs before the barriers (the walk has them already as values); what
the thread's stores are at the head of a loop with barriers, including stores after the
last barrier of the body, which belong to the phase the next iteration starts in; and the
translation of `at`, `entry` and `old`.

## Decided by the maintainer

2026-12-02:

- The postcondition that the expansion derives is always there, with or without an
  `ensures` on the kernel.
- It is stated per block and thread: it is what the proof gives, and what a kernel with one
  cell per thread means.
- The names `entry(buf)[i]` and `old(buf)[i]`.

2026-12-05:

- An `ensures` on a kernel is a statement about one block, and its proof follows the
  clause in `by { }`, with `at(buf, p)[i]` and the facts of the stores in scope.
- A value kept in a local across barriers is named by a loop invariant `local == e`.

## State

2026-12-02: the first two stages (kind A, and stores in loops) are in the expansion.

- `source/gpu_kernel/src/values.rs` decides whether a kernel is followed and works out, for
  every store to a buffer argument, the cell after the launch in terms of the device before.
  The inference gets the values of the stores from one more walk of the body, in which a
  load from a buffer the kernel stores to has a name (`Sym::At`, the model's `run.at`); the
  protocol of that walk is thrown away, so nothing about footprints and schedules changes.
- The expansion of a followed kernel has the parts of the table above. The promise is
  stated through `mine`: what the stores of one thread promise for a cell; `next` says it of
  every thread that may store to the cell. In the body the thread shows before every barrier
  and at the end that each cell it may store to is among its stores and that everything it
  stored is what its stores promise. A loop with a store carries both in its invariant
  (the cells of the iterations so far; the promise for everything stored so far).
- For a store in a loop the postcondition of `launch` is per block, thread and iteration,
  and `NAME::BUF_cell(b, t, v)` names the cell of iteration `v`.
- Every `launch` calls `launch_grid_v` and says which buffers hold what they held.
- Cases `values/` (KV1 to KV11): a rotation per block through a shared array, an update in
  place, a store under a condition, a value kept in a local across the barrier, a host that
  claims another value (rejected), a kernel that is not followed, two launches of which the
  second works on what the first left, a cell that no thread stores to, the input of a
  kernel that is not followed, a row filled in a loop, a row copied in a loop. A tamper
  experiment (`value-not-what-is-stored`): an expansion that says, consistently, that the
  kernel copies without rotating, and leaves out the proof in the body, is rejected by the
  model.

2026-12-09: kind B is in the expansion.

- A kernel with loops with barriers is followed if its barriers are outside every branch
  and in loops that are in no other loop, and if no block phase reaches across the head or
  the end of an iteration (there, the thread has no store in the phase it is in). The block
  phase of a store in such a loop is an expression of the loop variable, in the promise and
  in the proofs before the barriers; the loop keeps "the thread has no store in its phase"
  as an invariant. What such a kernel leaves in a buffer argument is not derived:
  `gpu-kernel followed` prints `NAME followed; underived BUF CODE: REASON`, and the
  documentation of `launch` says so.
- `ensures CLAUSE by { PROOF }` (`source/gpu_kernel/src/ensures.rs`). In a clause, `buf[i]`
  is a cell of a buffer argument after the launch, `old(buf)[i]` the cell before it, and
  `block_idx()`, `block_dim()`, `grid_dim()` are those of the block; in the proof,
  `at(buf, p)[i]` is the cell when the block enters block phase `p`. The clauses are the
  postcondition of a lemma about one block (`ensures__`), checked from the model's
  `block_ran`. Before the author's proof the lemma states, for every buffer and for all
  `p` and `i`, what `at(buf, p)[i]` is in terms of phase `p - 1` (the value of the store of
  that phase to the cell, with its thread and iteration solved for, or else what the cell
  held), and that the device ends with what the block left in a cell it stores to. Each
  `at(..)` the author writes unfolds one phase; an induction is the author's lemma over
  `|p: int| at(buf, p)[i]`. The postcondition of `launch` is the lemma for every block;
  a host asks about block `b` with `assert(NAME::block(b))`.
- Rejected with a reason: an `ensures` on a kernel that is not followed; `at(..)` in a
  clause; `thread_idx()` in an `ensures`; a shared array before or after the launch; a
  clause or a proof that names a buffer about which nothing is stated (a store in a loop
  without barriers, an asynchronous copy, a store whose thread is not found from an index
  `e + thread_idx()` or a condition `thread_idx() == e`). A clause that does not follow is
  reported at the clause.
- Cases KV15 to KV20: the tree reduction with its `ensures` and a host that learns the sum;
  the same without the proof and with a wrong clause (rejected); a number of rounds loaded
  from memory, with an induction lemma, and a host that learns what two blocks with two
  and three rounds leave; a loop with barriers without `ensures`; an `ensures` on a kernel
  that is not followed (rejected). Tamper experiment `round-adds-two`: an expansion that
  says, consistently, that a round adds 2 where the kernel adds 1 is rejected by the model.

2026-12-10: kind C is in the expansion.

- A loop invariant `local == e` of a `for v in lo..hi` loop with known bounds, about a
  local that the loop assigns, is taken as what the local holds at the head of an
  iteration: `e` becomes a value of the inference (`Sym::Spec`: the author's expression as
  a template, with the kernel's values in it as arguments), in the walk for values only.
  After the loop the local holds `e` for the variable's last value. The store of such a
  local has a value function like any other, and a store after the loop, in the last block
  phase, gets a postcondition of `launch` as in kind A, also when the number of barriers is
  not a constant. The invariant in the body is printed from the same template as the value
  function, so that Verus sees one term; it is checked like any invariant.
- In `e` and in any other specification of the body, `old(buf)[i]` is a cell of a buffer
  argument that the kernel never stores to, as it was before the launch, and
  `entry(buf)[i]` is a cell of a buffer or a shared array when the block entered the block
  phase the thread is in. In `e`, `thread_idx()` and the other launch queries are `nat`,
  and a loop variable, a parameter or a local of the kernel has its Rust type.
- In a loop with such an invariant, or with any invariant that names memory, a load from
  a buffer the kernel stores to comes with what its cell held one block phase back (the
  model's `step` for a phase the thread has left, and the store of that phase by the one
  thread that may have stored to the cell): that is what connects "the cell as this phase
  found it" to an invariant in terms of the memory before the launch.
- Not taken, and then an invariant like any other (the local is not known after the loop):
  an expression that mentions a local the inference does not know, a buffer by itself, a
  macro, a `match`; a local whose value then is a bound of a loop with accesses. (Until
  RFC 0011, stage 2, also a local whose value decides where or whether an access happens.
  Now the invariant stays taken, and a condition or an index that depends on the local is
  one the protocol does not know: a load under it may happen, a store under it is not
  followed.)
  A local named by `entry(..)` is followed into the stores, but the launch says nothing of
  it by itself: what a cell holds at the entry of a phase is for an `ensures`.
- Cases KV21 to KV25: a sum kept in a local across the barriers of a loop over tiles, and
  a host that learns one column; the same with an invariant that names the wrong column
  (rejected); a sum over a shared array in a loop without barriers; a local named by
  `entry(..)` and stored back in every round, with an `ensures` proved by induction;
  `old(..)` of a shared array (rejected). Tamper experiment `local-holds-other-column`:
  an expansion that says, consistently, that the local holds another column, with the true
  invariant in the body, is rejected by the model.
- A store after a loop with barriers whose value does not depend on what the rounds leave
  is now derived; where it loads from a buffer of the rounds, the reason printed by
  `gpu-kernel followed` is `load-origin` (it was `barrier-count`).

Where it differs from the example above. The maintainer confirmed these points, and those
of kind C above (2026-12-10):

- The stride of the reduction is written `let mut stride: u32 = 4; while stride > 0 { ..;
  stride = stride / 2; }`. A shift by a loop variable (`4 >> r`) is not a value the
  inference knows.
- The name `NAME::block(b)`, by which a host asks the postcondition about one block, is
  the expansion's choice, by analogy with `NAME::BUF_cell(b, t)`.
- The capability `kernel-postcondition` is gone: `ensures` is accepted.
- `old(buf)[i]` in the body is refused for a buffer the kernel stores to and for a shared
  array (the error names `entry(buf)[i]`).
- `old(..)` and `entry(..)` are accepted in every specification of the body, not only in
  an invariant `local == e`.
- Cells of type `f32` and of the 16-bit types did not come with kind C (Order, item 4).
