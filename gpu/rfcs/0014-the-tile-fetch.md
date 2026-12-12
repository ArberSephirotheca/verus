# RFC 0014: the tile fetch (zero fill, and copies of 16 bytes)

Status: accepted by the maintainer (2026-12-11), with the three choices as proposed: a copy
that takes nothing still names a cell of its source; one rule for 16 bytes; one name per
form in a `kernel fn`. The two rules are in the model (`Buf::cp_async_zfill`,
`Buf::cp_async16`, with `Thread::carries` and `Thread::clear_of_flights`), their kernels are
items of the model (`ZP1` to `ZV1` in `gpu/tests/model/async_copies`), what they assume is
in `gpu/ASSUMPTIONS.md`, and what one device does with the two instructions is in
`gpu/probes`. Stages 1 and 2 of the expansion are built. This file keeps what is not built.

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

3. **The staged tile as an operand** of the multiply-accumulate, with rows of zeros.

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
