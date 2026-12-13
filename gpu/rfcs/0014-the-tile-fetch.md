# RFC 0014: the tile fetch (zero fill, and copies of 16 bytes)

Status: accepted by the maintainer (2026-12-11), with the three choices as proposed: a copy
that takes nothing still names a cell of its source; one rule for 16 bytes; one name per
form in a `kernel fn`. The two rules are in the model (`Buf::cp_async_zfill`,
`Buf::cp_async16`, with `Thread::carries` and `Thread::clear_of_flights`), their kernels are
items of the model (`ZP1` to `ZV1` in `gpu/tests/model/async_copies`), what they assume is
in `gpu/ASSUMPTIONS.md`, and what one device does with the two instructions is in
`gpu/probes`. The three stages of the expansion are built. This file keeps what is not built.

## The kernel

The attention kernel this port aims at first fetches a tile of keys or of values from the
paged cache like this, in every thread:

```c
for (i = 0; i < ROWS_PER_THREAD; ++i) {
  const T *p = kv + offset[i];          // from the page table; 0 for a row beyond the last page
  for (j = 0; j < GROUPS_PER_ROW; ++j) {
    // cp.async.cg.shared.global [s + ...], [p], 16, (row < len ? 16 : 0)
    cp_async_16(&s[...], p, row < len);
    p += 16 bytes;
  }
  row += ...;
}
cp_async_commit();
...
cp_async_wait<0>();
__syncthreads();
```

The model can say it (`ZP2` is this loop, written by hand). A `kernel fn` can say it as the
two nested loops (`KC39`), or as one loop over the copies of the thread (`KC30`).

## What is built

```rust
cp_async_zfill(&s[i], &x[j], cond);      // 4 bytes; zeros if `cond` is false
cp_async16(&s[i], &x[j]);                // 16 bytes: the cells i .. i + 4 and j .. j + 4
cp_async16_zfill(&s[i], &x[j], cond);
```

in straight-line code and under conditions, on buffers of `u32` and of `f32` cells (stage 1;
the cases `KC12` to `KC24` in `gpu/tests/kernels/copies`). The author writes no footprint and no proof: the alignment and
the bounds are checked from the indices, and the host learns of every cell of the tile
whether it holds a cell of the source or zero. A copy that is not issued at all for a row
beyond the sequence (the kernel fetches its keys so, with a predicated instruction) is
`if cond { cp_async16(&s[i], &x[j]); }`. A condition that the inference does not know leaves
a kernel that is checked and whose values are not followed.

For the values, a load after several stores of a thread to one buffer in one block phase is
now followed back to its store when it is written as `m * w + c` and the stores as
`m * thread_idx() + c`: the four cells of a copy of 16 bytes are such stores.

The fetch loop (stage 2; the cases `KC25` to `KC45`):

```rust
for r in 0..2 {
    let g = 2 * thread_idx() + r;        // the row
    let inside = g < rows;
    cp_async16_zfill(&s[4 * g], &x[if inside { 4 * g } else { 0 }], inside);
}
cp_async_commit();
cp_async_wait(0);
sync_threads();
out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
```

Any of the four copies may be in a `for v in lo..hi` loop without barriers, also under a
condition, if the destination moves with `v` (or two iterations would copy to one cell). The
commit and the wait come after the loop, before or after a barrier (`KC28`: after a barrier
that the copies cross, the expansion says again what is in flight); the loop may be inside a
loop with barriers if the iteration that issues the copies also waits for them. The author
writes no invariant. The expansion states what the thread has in flight at the head of an
iteration: a cell with a copy in flight is the cell of an earlier iteration, and every
earlier iteration has its copy in flight, from that source, with that value. After the wait
each copy is a store of its iteration, and a load written as `m * w + c` after the barrier
names the thread and the iteration that staged its cell (so does a load after a plain store
in a loop, `KV29`). The source may come through a page table (`KC29`).

The loops may be nested, as the kernel above nests them (`KC39`; with copies of one cell
`KC41`):

```rust
for r in 0..2 {                          // the rows of the thread
    let g = 2 * thread_idx() + r;
    let inside = g < rows;
    for c in 0..2 {                      // the two copies of 16 bytes of a row
        cp_async16_zfill(&s[8 * g + 4 * c], &x[if inside { 8 * g + 4 * c } else { 0 }], inside);
    }
}
```

The destination has to move with the variable of each loop, and the statement at the head
of an iteration speaks of the iterations of both: the rows before this one with all their
copies, and of this row the copies before this one. What is rejected in one loop is rejected
in two: a second copy of the thread to cells with a copy in flight (`KC42`), two threads that
fetch the same row (`KC43`), a source beyond its buffer (`KC44`).

The fetch may run ahead of the work, as the loop over the tiles of that kernel has it
(`KC46`): the block works on the keys of a tile while its values are still in flight, and
on the values while the keys of the next tile are.

```rust
// before the loop: the keys and the values of tile 0, each a loop of copies and a commit
for t in 0..n {
    cp_async_wait(1);                    // the keys of tile t are complete
    sync_threads();
    acc = acc.wrapping_add(sk[8 * ((thread_idx() + 1) % 8) + 5]);
    sync_threads();                      // before the keys are fetched again
    for r in 0..2 {
        cp_async16(&sk[8 * thread_idx() + 4 * r], &k[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    cp_async_wait(1);                    // the values of tile t are complete
    sync_threads();
    acc = acc.wrapping_add(sv[8 * ((thread_idx() + 1) % 8) + 5]);
    sync_threads();
    for r in 0..2 {
        cp_async16_zfill(&sv[8 * thread_idx() + 4 * r], &v[(t + 1) * 64 + 8 * thread_idx() + 4 * r], t + 1 < n);
    }
    cp_async_commit();
}
cp_async_wait(0);
sync_threads();
```

So the copies of a loop are in flight where the loop over the tiles begins an iteration.
The statement at its head says of every loop of copies which iteration of the loop over
the tiles has its copies in flight there: the copies issued before the loop in the first
iteration, those of the iteration before in every other. The author writes no invariant
here either. Rejected are a load of a cell whose copy is still in flight (`KC47`), and a
fetch of the next tile that is issued one barrier too early, while other threads still load
this one (`KC48`, a data race). With one shared array for every tile, fetched again before
the wait, the copy itself is to cells of copies in flight (`KC40`). With two arrays taken
in turn, one for the tile in use and one for the tile in flight, the kernel verifies
(`KC49`), and a load from the array that is being fetched does not (`KC50`). The tiles may
be operands of the multiply-accumulate (`KM31`). What such a kernel leaves is derived
where an invariant of the author says what its locals hold (RFC 0015, stage 1: `KC53`,
`KC54`), and not for the product (below).

The body of a kernel with a loop of copies is verified in pieces (below), each with three
times the usual limit of the solver (30), and an iteration of a loop that fetches ahead in
stretches (below).

The staged tile as an operand of the multiply-accumulate (stage 3; the cases `KM20` to
`KM29` in `gpu/tests/kernels/tensor`):

```rust
let inside = thread_idx() / 2 < rows;    // thread t fetches half t % 2 of row t / 2
cp_async16_zfill(&sq[4 * thread_idx()], &q[if inside { 4 * thread_idx() } else { 0 }], inside);
cp_async_commit();
cp_async_wait(0);
sync_threads();
let g = thread_idx() / 4;
let t = thread_idx() % 4;
let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
let d = mma_bf16(acc, a, b);
```

A register that a lane loads from shared memory is stated as what the copy to its cell
carried: a cell of the source, or zero where the copy did not take its source. The copy is
found from the index of the load: the thread, for a copy in a loop the iteration, and for a
copy of 16 bytes which of its four cells, which may depend on the lane (the four lanes of a
group load the four cells of one copy). The expansion shows of each such cell, in a lemma of
its own, that the thread named issues the copy and is the only one that may write the cell.
The host then learns an element of the result as the device's function of a row of the
source, and of a row of zeros where the tile has none (`KM20`; with the fetch loop `KM21`; the
tile of the keys as B `KM22`). A product with no barrier between the wait and the loads of
the lanes is a data race (`KM23`); a tile of which a part is never fetched is rejected at the
instruction (`KM24`). The same now holds for a register staged by a store in a loop (`KM27`).

The product may be the accumulator of a loop, with its registers loaded from the tile in
every step (`KM28`: a tile of 32 columns, taken in two steps of sixteen):

```rust
let mut d = [0.0; 4];
for i in 0..2 {
    let a = [sq[g * 16 + i * 8 + t], sq[(g + 8) * 16 + i * 8 + t],
             sq[g * 16 + i * 8 + t + 4], sq[(g + 8) * 16 + i * 8 + t + 4]];
    let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
    d = mma_bf16(d, a, b);
}
```

The cell of a register is then another in every step, and so is the thread whose copy
staged it; the lemma is stated for one step. The host learns an element of the result as
the steps of the device's function one after the other, each on sixteen columns of a row of
the source, or of zeros. The tile may be fetched by a loop of copies, as the kernel above
fetches it (`KM29`).

### The body in pieces

Checked as one query, every step after the wait is checked together with all that the model
says of the copies before it, and that costs the solver many times what either part costs.
So the body of a kernel with copies is cut at a block barrier of its own block at which the
thread has no copy in flight. What comes before the barrier is a function of its own
(`body_until_K` in the expansion, a function that every thread enters, as the body is), and
what comes after is verified with what that function ensures in place of all it did: where
the thread is in its schedules, that it has no store of its own in the new block phase, and
that it has no copy in flight. Nothing else is needed: what the copies left in shared memory
is a fact about the launch, which the model gives the part after as it did before. Nothing
in the trusted model changes; the pass that checks which functions every thread of a warp
enters already allows such a function.

The two parts share the thread and the arguments of the kernel. A local that is declared
before the barrier and named after it has to be one that the part after can compute again:
a `let` that cannot be assigned, of a value that is a function of the thread and the launch,
with no load in it (`let g = thread_idx() / 4;`). With any other such local the body is not
cut.

The copies of loops are cut off twice more, by the same rule for locals. The loops that
issue them end a piece, which ensures what the thread then has in flight, in the words of
the loops' invariant: a cell with a copy in flight is the cell of an iteration, and every
iteration has its copy in flight, from that source, with that value. The wait that ends them
ends the next piece, which ensures that the copies are stores of the thread, each of the
value its copy carried, and that the thread has stored nothing else: a load between the wait
and the barrier, of a cell that the block staged in the phase before, gets what that phase
left (`KC45`). These two cuts are made in a block phase in which the thread stores nothing
but the copies of loops, in the statements of the body itself. After a plain store, or with
a single copy in flight, the body is cut at the barrier only.

In nested loops a copy of 16 bytes is issued through a function of the expansion
(`copy16__`). Its body is the call of the model's `cp_async16`; its contract repeats the
model's preconditions and states the model's postcondition in another form: the four new
copies are in flight, every copy that was in flight is as it was, and no other is. The model
states it as the map of the copies in flight with four more entries, and in nested loops the
solver then looked every cell of the invariants up through the four entries again in every
branch of its search: of 40,584 instantiations in the loops of one such fetch, 35,732 were
of the axiom about a lookup after an insertion at another key. The function is verified as
every function of the expansion is, so nothing is assumed. A precondition that fails at
such a copy is reported at the copy, with the name and the sentence of the model's
obligation as the message (`async-in-flight: access to a cell of a copy of this thread that
is in flight`, `KC42`), not with a pointer to the clause of the model. The function is
written for each kernel that needs it, not once next to the model (the maintainer's
decision, 2026-12-12): what is next to the model is read with it.

Under six solver seeds, in units of the solver (the usual limit is 10):

| case | in one piece | the part with the product | the part with the copies |
|---|---|---|---|
| `KM20`, one copy for a thread | 4 to 6 | 2 to 3 | 0.1 |
| `KM21`, `KM22`, a loop of copies | 9 to 16 | 1 to 3 | 2 |
| `KM28`, two copies, the product in two steps | 9 to 17 | 4 to 5 | 1 |
| `KM29`, a loop of copies, the product in two steps | 27 to 46, and more than 100 under one seed | 5 to 11 | 2 |

The part with the product has five times the usual limit (50), a part with a loop of
copies three times. The same product on a tile staged by plain stores takes 2 to 4 (`KM27`).

With the copies of loops cut off as well, under six seeds:

| case | the loops | the commit and the wait | after the barrier |
|---|---|---|---|
| `KC25`, a loop of copies of 16 bytes | 1.0 to 1.5 | 0.1 to 0.2 | less than 0.1 |
| `KC30`, the two loops written as one | 1.8 to 3.8 | 0.1 | less than 0.1 |
| `KC39`, two nested loops | 2.3 to 3.7 | 0.1 | less than 0.1 |
| `KC41`, two nested loops, copies of one cell | 0.4 | less than 0.1 | less than 0.1 |
| `KM21`, a loop, then the product | 0.7 to 0.9 | 0.1 | 1.8 to 2.8 |
| `KM29`, a loop, then the product in two steps | 0.5 to 0.6 | 0.2 | 3.6 to 8.1 |
| `KM30`, two nested loops, then the product | 2.2 to 2.3 | 0.1 | 1.2 to 1.5 |

With the model's function called in them, the loops of one such fetch took 16 to 37 units,
against a limit of 30; with the function above, 2 to 5.

The definition of an element of a product is folded in the expansion (the maintainer's
decision, 2026-12-12): a lemma about an element opens it, with `reveal(tile::mma_0_d);` as
its first statement, and a host does not (`KM20`, `KM21`, `KM22`; every case with such a
lemma). Where the product is the accumulator of a loop, the expansion states in a lemma of
its own (`mma_K_carried`) that the register at the head of the next iteration is the lane's
fragment of that result, and uses it after the instruction.

What a host cost the solver depended on the solver's seed: under seven seeds the host of
`KM20` took at most 0.2 units under four, 19 and 25 under two, and more than 100 under one.
The definition of the element was not the cause. The postcondition of `launch` says of every
store what the cell holds (a clause to be asked about the cell of a thread, by the name
`BUF_cell`), and that every other cell holds what it held: a cell that no thread stores to.
That last clause named its threads by `BUF_cell` too. To show it for one cell the solver
takes a thread of which it knows nothing; under that name the thread asked the first clauses
about its cells, each of them a cell of the buffer to ask the last clause about, with a
thread of its own, and so on without end. In the host of `KM6`, of 989 instantiations 402
were of the last clause and 119 of each clause about a cell. The last clause now names its
threads by a name of its own (`BUF_other__`). Under six seeds the hosts of `KM6`, `KM20`,
`KM21` and `KR7` then take at most 0.1 units, with the definition folded and with it open;
folded and without that change, the host of `KM6` took 1.5 to 42.5 and that of `KR7` 16.8 to
84.7.

### An iteration in stretches

An iteration of a loop that fetches ahead begins and ends with copies in flight, so the
rule above finds no barrier to cut it at. Not cut, the body of the kernel above took 31 to
74 units of the solver under six seeds, against a limit of 30.

So the iteration is cut into stretches, and each is a function of the expansion
(`stretch_K`). Like the body it is a function that every thread of the block enters
(`block(convergent)`), so the barriers of the stretch are inside it. It takes the thread,
the state in which the thread entered the body (named before the loop), the variables of
the loops around it and the locals that it names, and it returns the locals that it
assigns. It requires the statement of the point where it starts and ensures that of the
point where it ends: where the thread is in its schedules, which copies it has in flight,
in the words of the statement at the head of the loop, that it has stored nothing since the
last barrier, and what is known of the locals. The iteration is the calls of these
functions one after the other, and of a stretch the solver has only what it ensures.

A stretch ends after a barrier and after a statement that issues copies, where the thread
has stored nothing since the last barrier, and not between a `let` and a statement that
names what it declared. The iteration of the kernel above has seven: the wait and the
barrier; the load and the barrier; the loop that fetches the keys; the commit, the wait and
the barrier; the load and the barrier; the loop that fetches the values; the commit. The
running sum is an argument and the result of the two stretches with a load
(`acc = self.stretch_1(th__, e__, t, acc);`).

A loop of copies in a stretch is verified from its invariant alone
(`loop_isolation(true)`), so the invariant also says where the loop stands: the launch and
the thread, the variables of the loops around it and the conditions on the way, its own
bounds. A copy of 16 bytes in it is issued through `copy16__`, as in nested loops.

Nothing in the trusted model changes and nothing is assumed. A stretch is verified as every
function of the expansion is, and the pass that checks which functions every thread of a
block enters checks its calls. A loop of one trip around the statements of a stretch would
make the solver forget as much without a function, and that pass rejects the barrier in
it: the condition of such a loop is a variable that its body assigns, and the pass takes a
condition to be the same in every thread only if no variable in it is ever assigned. The
lie of `gpu/tools/tamper.py` about such a kernel (`ahead-copy-declared-late`) declares the
copies of `KC48` as in flight one block phase later than they are issued, which hides the
race from the generated lemmas; the model rejects the copy.

Under six solver seeds, in units of the solver (a stretch and the body have the limit 30):

| case | the body, its stretches as calls | a stretch with loops of copies | every other stretch |
|---|---|---|---|
| `KC46`, keys and values | 7.9 to 10.6 | 0.4 to 1.2 | at most 0.6 |
| `KC49`, two arrays in turn | 1.7 to 2.2 | 2.3 to 3.6 | at most 1.3 |
| `KM31`, keys and values, each the operand of a product | 12.3 to 14.6 | 0.6 to 1.8 | at most 3.3 |

A copy of 16 bytes is stated as four cells in all of this. Stated as one range of cells it
made the loops of copies and the body cost more, beyond their limits, not less.

A kernel with a copy has no CUDA twin (RFC 0010). When it has one, a `__shared__` array that
is the destination of a copy of 16 bytes is to be declared with `alignas(16)`.

## What is not built

Of stage 2:

- **An iteration of a loop that fetches ahead which is not cut into stretches.** Among
  the cases (`round` in `source/gpu_kernel/src/infer.rs` has all of them): at the head or
  at the end of an iteration the thread has stored since the last barrier, by a plain store
  or by a wait that completed copies; the loop is under a condition that the inference does
  not know; the body of the kernel assigns one of its scalar arguments, or declares
  something else by the name of an argument; a stretch would contain a macro call; a
  stretch names a local whose declaration does not show its type (`let mut acc = 0;` and
  not `let mut acc = 0u32;`). The iteration is then one query, as before.

Of stage 3:

- **The product on a tile that is fetched in every round of a loop with barriers** (`KM26`,
  the loop over the tiles of the kernel above; with the fetch running ahead `KM31`). It is
  checked: no data race, no access to a cell of a copy in flight, complete warps. What the
  rounds leave is not derived. The values of such a loop are stated by an invariant of the
  author (RFC 0007), and what a cell of a tile that copies staged holds at a load is derived
  since stage 1 of RFC 0015; a register loaded from such a tile for the product is its
  stage 2, which is not built.
- **The product in steps on a tile that a loop of copies fetched, in a body that is not
  cut** between the two: a register loaded from a cell that moves with the step, where a
  copy in a loop staged the cell, and a local that was loaded or may be assigned is declared
  before the barrier and named after it. In one piece that body verifies with too little to
  spare (the last row of the table). The kernel is checked, and its values are not derived.
  The way out is to declare that local after the barrier.
- **What the product leaves on a tile that two nested loops fetched** (`KM30`). The kernel
  is checked, and its values are not derived. A thread fetches two rows there, so row `w` of
  the tile is what thread `w / 2` copied in iteration `w % 2` of its outer loop; a load is
  traced to the copy that staged its cell only where the iteration is a constant (`KC39`,
  `KM21`), not where it is computed from the row.
- **A cut anywhere else**: at a barrier under a condition, in a loop with barriers whose
  iterations begin with no copy of a loop in flight, or in a kernel without copies. The
  rounds of such a loop are still one query each with all that is before them.

## Not in this RFC

- A copy of size 0 whose source address is beyond its buffer (a kernel that advances its
  pointer row by row past the end of a contiguous buffer). `ZN1` is that kernel, rejected at
  `bounds`. Allowing it weakens a precondition, so every kernel verified today stays
  verified; it assumes that the device does not load from the address, which PTX does not
  say.
- The swizzled layout of a tile in shared memory (the kernel computes the destination with
  an exclusive or, to avoid bank conflicts): an index with bit operations, and a footprint
  that is a permutation of the plain one.
- `ldmatrix`, which loads the tile from shared memory into the registers of the
  multiply-accumulate: an RFC of its own.
- Copies of 8 bytes, source sizes between 0 and the copy size, and the bulk copies.
- What a row that was not fetched holds (the keys): nothing is known of it, and a kernel
  that masks such rows is not yet shown to compute the same result.
