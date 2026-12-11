# RFC 0014: the tile fetch (zero fill, and copies of 16 bytes)

Status: proposed (2026-12-11). Nothing of it is in the trusted model or in the expansion. The
two rules are in a copy of the model, `gpu/proto/zfill/gpu_zfill.rs` (the model and 118 lines;
`diff gpu/lib/gpu.rs gpu/proto/zfill/gpu_zfill.rs` shows them), and the kernels of
`gpu/proto/zfill` are checked against that copy (`gpu/proto/zfill/run.sh`).

## The problem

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

Three things in it cannot be said today.

1. **The source size.** A row beyond the sequence is not loaded: the instruction has source
   size 0 and the 16 bytes of the tile are filled with zeros. The model's copy always takes
   its source.
2. **16 bytes with one instruction.** The model's copy is of one cell (4 bytes).
3. **Several copies of a thread without a barrier in between**, issued by a loop. The model
   has no difficulty with it; the expansion refuses it (`async-loop`).

The first two are rules of the model, and so they are proposed here with a prototype and
kernels that attack it. The third is work in the expansion (stage 2 below).

## Zero fill

PTX: "Operand src-size represents the size of the data in bytes to be copied from src to dst
and must be less than or equal to cp-size. In such case, remaining bytes in destination dst
are filled with zeros."

The proposed operation is `Buf::cp_async` with one more argument, `take`, and one more fact:

```rust
pub fn cp_async_zfill<K: Protocol>(&self, i: u32, src: &Buf, j: u32, take: bool, th: &mut Thread<K>) -> (v: Ghost<u32>)
    requires
        // every clause of `cp_async`, unchanged
    ensures
        // the copy is in flight from (src, j) to (self, i) and carries `v`, as in `cp_async`
        old(th).carries(src.id(), j as int, take, v@),
```

`carries` says: `v` is zero if `take` is false, and otherwise what `cp_async` says of it. So
a copy that fills with zeros is a copy whose value is known without looking at the source.
Everything else is the rule of a copy: the zero is the thread's store at the wait that ends
the copy, nobody loads from the destination before, the footprints declare both cells in
every block phase that the copy is in flight in.

The argument that the reference speaks for the device is the one of `cp_async`. A copy that
fills with zeros behaves as a copy from a cell that holds zero and that no thread stores to,
and a kernel with such a cell is a kernel like any other for the theorem about copies
(`warpDRF-core`, branch `lean`): no statement there changes. What is taken from PTX is the
sentence above.

### Choice 1: does a copy that takes nothing still name a cell of its source?

- **(a) Yes (proposed).** The index is in bounds, the footprint declares the cell as read,
  and the thread does not store to it while the copy is in flight, whatever `take` is. The
  rule then says nothing about what the device does with the address of a source of size 0.
  The kernel above meets it: its page lookup gives offset 0 for a row beyond the last page,
  and nobody stores to the cache.
- **(b) No.** With `take` false the index is free and the footprint has no load. This is
  needed for a kernel that advances its pointer row by row past the end of a contiguous
  buffer and gives the source size 0 there. It assumes that the device does not load from
  the address. PTX says of the `ignore-src` form that the source data "should be ignored
  completely", and does not say that the address is not accessed.

Going from (a) to (b) later weakens a precondition, so every kernel verified under (a) stays
verified. `ZN1` is the kernel that (b) would accept.

## Copies of 16 bytes

PTX: "cp-size can only be 4, 8 and 16", and of every memory instruction: "The address must
be naturally aligned to a multiple of the access size. If an address is not properly
aligned, the resulting behavior is undefined."

The proposed operation `Buf::cp_async16(i, src, j, take, th)` is four copies of one cell
each, from the cells `j .. j + 4` to the cells `i .. i + 4`, issued together into the open
group, each with the rule of `cp_async_zfill`: four cells in bounds on both sides, four
copies declared by the footprints, none of the cells in a copy of this thread that is in
flight, and a sequence of four values. Two clauses are new (`async-align`): `i % 4 == 0`
and `j % 4 == 0`. That one instruction is modelled as four copies adds nothing to the
argument: whether the 16 bytes land together or one cell after the other, nobody loads from
them before the wait.

That an index which is a multiple of four cells is an address which is a multiple of 16
bytes is a new assumption, about the allocator of the device and about a backend:

> A buffer starts at a multiple of 16 bytes. A backend must place a `__shared__` array so.

It would go into `gpu/ASSUMPTIONS.md` with the rule. The CUDA that `gpu-kernel emit-cuda`
writes would declare a `__shared__` array that is the destination of such a copy with
`alignas(16)`.

The source size is 16 or 0, as in the kernel above. Other source sizes and copies of 8 bytes
are not proposed.

### Choice 2: one rule for 16 bytes, or a rule for any number of cells?

- **(a) `cp_async16` as above (proposed)**: the instruction that the kernel has, with every
  clause written out for four cells.
- **(b)** a rule with a count `n` (1, 2 or 4 cells) and quantified clauses. Shorter in the
  model, and it would cover copies of 8 bytes; its clauses are over a bound variable, which
  is harder to read and to blame an obligation on.

## The spelling in a `kernel fn`

For the maintainer to choose; nothing of it is in the expansion.

### Choice 3

- **(a) One name per form (proposed).**

  ```rust
  cp_async_zfill(&s[i], &x[j], cond);      // 4 bytes; zeros if `cond` is false
  cp_async16(&s[i], &x[j]);                // 16 bytes: the cells i .. i + 4 and j .. j + 4
  cp_async16_zfill(&s[i], &x[j], cond);
  ```

- **(b) The size as a parameter**: `cp_async::<16>(&s[i], &x[j])` and
  `cp_async_zfill::<16>(&s[i], &x[j], cond)`.

A copy that is not issued at all for a row beyond the sequence (the kernel fetches its keys
so, with a predicated instruction) is `if cond { cp_async16(&s[i], &x[j]); }`, which needs no
rule: a `cp_async` under a condition is followed today.

## Stages of the expansion

1. **Zero fill and 16 bytes in straight-line code and under conditions.** The footprints
   (four cells a copy), the alignment and the bounds from the indices, and the value the
   host learns: the cell of the source or zero. The target is `ZP1`.
2. **Families of copies**: `cp_async*` in a `for` loop without barriers, with the commit and
   the wait after it. What the thread has in flight after `r` rounds is a set indexed by the
   loop variable; the target is `ZP2`, whose invariant (`fetching`) is what the expansion
   would have to state. This is the first point of stage 3 of RFC 0010.
3. **The staged tile as an operand** of the multiply-accumulate, with rows of zeros.

## What the kernels show

`gpu/proto/zfill/items.txt`; each is checked against the copy of the model, and the suites
of `gpu/tests/model` and `gpu/tests/kernels` come out against the copy as they do against
the model (`./run.sh --model`, `./run.sh --kernels`).

| | |
|---|---|
| `ZP1` | zero fill, staged through shared memory: the host reads back the cell of the source from one thread and zero from another |
| `ZP2` | a tile fetch: two copies of 16 bytes per thread in a loop, one group, rows of zeros beyond the source, and the host reads back three cells of the tile |
| `ZS1`, `ZS2` | the two kernels that the rejected ones change in one place each |
| `ZN1` | a source of size 0 beyond the end of the buffer (`bounds`; see choice 1) |
| `ZN2` | the destination loaded and stored before the wait, where the copy carries zero (`async-in-flight`) |
| `ZN3` | the kernel, and the host, say that a zero is something else |
| `ZN4`, `ZN7` | a footprint without the destination of a copy that takes nothing; without the source (`async-footprint`) |
| `ZN5` | a promise that does not know of the zero fill (`values`) |
| `ZN6` | a neighbour loads the zero without a barrier (`race-free`) |
| `ZN8`, `ZN9` | a source, a destination, in the middle of a group of 16 bytes (`async-align`) |
| `ZN10` | a source that ends inside the 16 bytes (`bounds`) |
| `ZN11` | a footprint with one cell of the four (`async-footprint`) |
| `ZN12`, `ZN13` | a copy of 16 bytes over a copy in flight; a loop that does not advance its row (`async-in-flight`) |
| `ZV1` | probes: the new contracts are not contradictory, and do not say more than the above |

## Not in this proposal

- The swizzled layout of a tile in shared memory (the kernel computes the destination with
  an exclusive or, to avoid bank conflicts): an index with bit operations, and a footprint
  that is a permutation of the plain one.
- `ldmatrix`, which loads the tile from shared memory into the registers of the
  multiply-accumulate: an RFC of its own.
- Copies of 8 bytes, source sizes between 0 and the copy size, and the bulk copies.
- What a row that was not fetched holds (the keys): nothing is known of it, and a kernel
  that masks such rows is not yet shown to compute the same result.

## A correction that comes with it

The comment of `Buf::cp_async` and RFC 0010 write the instruction of a copy of one cell as
`cp.async.cg.shared.global ..., 4`. PTX has the `.cg` form for 16 bytes only; a copy of 4
bytes is `cp.async.ca.shared.global`. Nothing depends on it (the model does not speak of
caches), and the two texts would be corrected with this rule.
