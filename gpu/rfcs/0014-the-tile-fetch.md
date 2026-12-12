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

The model can say it (`ZP2` is this loop, written by hand). A `kernel fn` can say it as one
loop over the copies of the thread (`KC30`), and not yet as two nested loops.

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

The fetch loop (stage 2; the cases `KC25` to `KC40`):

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
commit and the wait come after the loop, before or after a barrier; the loop may be inside a
loop with barriers if the iteration that issues the copies also waits for them. The author
writes no invariant. The expansion states what the thread has in flight at the head of an
iteration: a cell with a copy in flight is the cell of an earlier iteration, and every
earlier iteration has its copy in flight, from that source, with that value. After the wait
each copy is a store of its iteration, and a load written as `m * w + c` after the barrier
names the thread and the iteration that staged its cell (so does a load after a plain store
in a loop, `KV29`). The source may come through a page table (`KC29`).

The body of a kernel with such a loop is one query with these statements at every step, and
is given three times the usual limit of the solver. Each accepted case verifies under every
one of six solver seeds at 8 units; the limit is 30.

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
the source, or of zeros.

The body of a kernel with a product on what copies staged is given five times the usual
limit: every step after the wait is checked together with what the model says of the
copies before it. Under six solver seeds the body took 4 to 6 units with one copy for a
thread (`KM20`), 9 to 16 with a loop of copies (`KM21`, `KM22`) and 9 to 17 with two copies
and the product in two steps (`KM28`); the limit is 50. The same product on a tile staged
by plain stores takes 2 to 4 (`KM27`).

A host that asks about several cells of the result states each before it asks for the next
(`KM20`): two questions asked together cost the solver a hundred times as much.

A kernel with a copy has no CUDA twin (RFC 0010). When it has one, a `__shared__` array that
is the destination of a copy of 16 bytes is to be declared with `alignas(16)`.

## What is not built

Of stage 2, two shapes are rejected by name (`async-loop`):

- **Copies in two nested loops without barriers** (`KC39`). The expansion can state them, and
  the proofs verify, with too little to spare: the same fetch with its values exceeded the
  usual limit under one solver seed in six, and without its values under one in six at 0.6
  of the limit. The way out today is one loop over the copies, with the row and the group
  computed from its variable (`KC30`, `k / 2` and `k % 2`). A cheaper statement would be the
  one `ZP2` makes by hand: by cell, with the iteration computed from the cell.
- **Copies of a loop that are in flight where a loop with barriers begins an iteration**
  (`KC40`): a pipelined fetch, which issues the tile of the next round while this round
  runs. With one copy per round it is built (RFC 0010); for the copies of a loop the
  statement at the head of the outer loop is not worked out.

Of stage 3:

- **The product on a tile that is fetched in every round of a loop with barriers** (`KM26`,
  the loop over the tiles of the kernel above). It is checked: no data race, no access to a
  cell of a copy in flight, complete warps. What the rounds leave is not derived, as for
  every asynchronous copy in or after a loop with barriers: the values of such a loop are
  stated by an invariant of the author (RFC 0007), and none can yet speak of a tile that
  copies staged.
- **The product in steps on a tile that a loop of copies fetched** (`KM29`): a register
  loaded from a cell that moves with the step, where a copy in a loop staged the cell.
  Either alone is built (`KM28`, `KM21`). Together the expansion can state them and the
  proofs verify, with too little to spare: the body took 27 to 46 units under five solver
  seeds and exceeded 100 under a sixth. The kernel is checked, and its values are not
  derived. The way out today is to write the copies of a thread out, as `KM28` does. Why
  the two together cost so much more than either is not found: the solver instantiates few
  quantifiers there, and hiding the definitions of the product from the body did not help.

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
