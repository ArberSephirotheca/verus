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
- No store in a loop, and at most one store to a buffer in a block phase (one store in all,
  for a buffer argument).
- The index and the condition of a store do not depend on a loaded value.
- The stored value is one the inference follows: built from loads, the launch, the thread
  and the parameters by the operations it knows. A local assigned in a loop is not; a load
  from a buffer after the thread's own store to it in the same block phase is not (it may
  return that store).
- For the postcondition: a loaded cell is followed back to the last store to its buffer in
  an earlier block phase (through any number of phases in which nobody stores to the
  buffer), and the thread that stored is found if the index of that store is
  `e + thread_idx()`. A load from a shared array that no store precedes has no value to
  follow back to.

Also not yet: an `ensures` written by the author (it is not accepted on a kernel); kinds B
and C.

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

## Decided by the maintainer (2026-12-02)

- The postcondition that the expansion derives is always there, with or without an
  `ensures` on the kernel.
- It is stated per block and thread: it is what the proof gives, and what a kernel with one
  cell per thread means.
- The names `entry(buf)[i]` and `old(buf)[i]`.

## State

2026-12-02: the first stage (kind A) is in the expansion.

- `source/gpu_kernel/src/values.rs` decides whether a kernel is followed and works out, for
  every store to a buffer argument, the cell after the launch in terms of the device before.
  The inference gets the values of the stores from one more walk of the body, in which a
  load from a buffer the kernel stores to has a name (`Sym::At`, the model's `run.at`); the
  protocol of that walk is thrown away, so nothing about footprints and schedules changes.
- The expansion of a followed kernel has the parts of the table above, and `launch` calls
  `launch_grid_v`. Of the 93 cases the suite had then, 25 have a kernel that is followed; the
  others fall back, most often because the number of barriers is not a constant (21), for a
  warp barrier (9), a stored value the inference does not follow (9) or a store in a loop
  (8). No case changed its verdict.
- Cases `values/` (KV1 to KV9): a rotation per block through a shared array, an update in
  place, a store under a condition, a value kept in a local across the barrier, a host that
  claims another value (rejected), a kernel that is not followed, two launches of which the
  second works on what the first left, a cell that no thread stores to, and the input of a
  kernel that is not followed. A tamper experiment
  (`value-not-what-is-stored`): an expansion that says, consistently, that the kernel copies
  without rotating, and leaves out the proof in the body, is rejected by the model.
