# RFC 0014: the tile fetch (zero fill, and copies of 16 bytes)

Status: accepted by the maintainer (2026-12-11), with the three choices as proposed: a copy
that takes nothing still names a cell of its source; one rule for 16 bytes; one name per
form in a `kernel fn`. The two rules are in the model (`Buf::cp_async_zfill`,
`Buf::cp_async16`, with `Thread::carries` and `Thread::clear_of_flights`), their kernels are
items of the model (`ZP1` to `ZV1` in `gpu/tests/model/async_copies`), what they assume is
in `gpu/ASSUMPTIONS.md`, and what one device does with the two instructions is in
`gpu/probes`. Stage 1 of the expansion is built. This file keeps what is not built.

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

The model can say it (`ZP2` is this loop, written by hand). A `kernel fn` can say one round
of it, and not yet the loop: it refuses copies in a loop without a barrier (`async-loop`).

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

A kernel with a copy has no CUDA twin (RFC 0010). When it has one, a `__shared__` array that
is the destination of a copy of 16 bytes is to be declared with `alignas(16)`.

## Stages of the expansion that are not built

2. **Families of copies**: `cp_async*` in a `for` loop without barriers, with the commit and
   the wait after it. What the thread has in flight after `r` rounds is a set indexed by the
   loop variable; the target is `ZP2`, whose invariant (`fetching`) is what the expansion
   would have to state. This is the first point of stage 3 of RFC 0010.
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
