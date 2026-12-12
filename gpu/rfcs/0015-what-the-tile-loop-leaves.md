# RFC 0015: what the loop over the tiles leaves

Status: proposed (2026-12-12). Nothing in the trusted model changes, and stage 1 adds no
syntax. Stage 1 has two targets written by hand and two rejected variants (`TL1`, `TL2`,
`TLN1`, `TLN2` in `gpu/tests/model/tile_loop`), checked against the model as it is. Stages
2 and 3 have no target yet: what is said of them comes from small probes, and is marked so.

## The kernel

The attention kernel this port aims at first works through the cache tile by tile. In
every thread:

```c
// before the loop: fetch the keys and the values of tile 0 (cp.async), a commit for each
for (iter = 0; iter < num_iterations; ++iter) {
  cp_async_wait<1>();  __syncthreads();   // the keys of this tile are complete
  // s = q * k^T                          mma.sync on the tile in shared memory
  // m, d, o: the running maximum and sum of every row; o is scaled by a factor per row
  __syncthreads();
  // fetch the keys of the next tile
  cp_async_wait<1>();  __syncthreads();   // the values of this tile are complete
  // o += s * v                           mma.sync, accumulated over all tiles
  __syncthreads();
  // fetch the values of the next tile
}
cp_async_wait<0>();  __syncthreads();
// the output is made from o and d, and stored
```

What the host should learn is what the output holds, as a function of what the cache and
the queries held at the launch.

## What is proved of such a loop today

That it is safe: no data race, no access to a cell of a copy in flight, every lane of a warp
at each `mma.sync` (`KC46`, the loop above with sums in place of the products; `KM26` and
`KM31` with products). What it leaves is not derived. The launch of such a kernel says
nothing about the buffers the kernel stores to, for one of two reasons that the expansion
gives by name:

- a copy is issued and completed in a loop with barriers (`KM26`);
- a copy issued in one iteration is completed in the next, so a block phase goes on across
  the head of an iteration (`KC46`, `KM31`).

The same loop with the tile staged by plain stores is followed (`KV21`):

```rust
for t in 0..n
    invariant
        acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
{
    s[thread_idx()] = x[t * 64 + thread_idx()];
    sync_threads();
    acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
    sync_threads();
}
out[thread_idx()] = acc;
```

The author states what the running sum holds at the head of an iteration (RFC 0007: an
invariant `local == e`), and says nothing about the tile. The expansion knows what a store
of iteration `t` stores, and a load after the barrier gets that.

## Stage 1: the copies of an iteration

### What the author writes

The same, with copies. A tile is fetched one iteration ahead, into the array that the
block has just finished with:

```rust
// the sum of cell `c` of the first `t` tiles of `x`
pub open spec fn partial(x: spec_fn(int) -> u32, c: nat, t: nat) -> u32
    decreases t,
{
    if t == 0 { 0 } else { wadd(partial(x, c, (t - 1) as nat), x((t - 1) * 64 + c)) }
}

kernel fn tiles(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf(64);
    let mut acc: u32 = 0;
    cp_async(&s[thread_idx()], &x[thread_idx()]);            // tile 0
    cp_async_commit();
    for t in 0..n
        invariant
            acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
    {
        cp_async_wait(0);                                    // tile t is complete
        sync_threads();
        acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
        sync_threads();                                      // before the tile is fetched again
        let more = t + 1 < n;
        cp_async_zfill(&s[thread_idx()], &x[if more { (t + 1) * 64 + thread_idx() } else { 0 }], more);
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = acc;
}
```

The invariant is the one of `KV21`, word for word. A host that uploads `x[4] = 10` and
`x[68] = 20` and launches the kernel with two tiles learns that `out[3]` is 30: thread 3
sums cell 4 of each tile.

```rust
dev.upload(&x, 4, 10);
dev.upload(&x, 68, 20);
tiles::launch(&mut dev, 1, 64, 2, &x, &out);
assert(tiles::out_cell(0, 3));
proof { reveal_with_fuel(partial, 3); }
let a = dev.download(&out, 3);
assert(a == 30);
```

There is no invariant about the tile, and none is needed. An invariant of the author is
about what one thread holds in its locals. What the tile holds is a fact about the whole
block: which thread's copy staged a cell, and what that copy carried. The model gives that
fact to every thread after the barrier, once the kernel has said what each block phase
leaves in a cell. The expansion can say that from the code.

### What the expansion states

The model already has all of it: a copy in flight carries what its source held when it was
issued, and the wait makes it a store of the thread, of that value, in the block phase of
the wait. The expansion states today where the copies are in flight. For the values it adds:

- **What a copy carries**, as a function of the thread and of the iteration that issue it.
  Here: the copy before the loop carries cell `tid` of `x`; the copy of iteration `t`
  carries cell `(t + 1) * 64 + tid`, or zero in the last iteration. It is the cell of the
  source at the launch, because the kernel has no store to the source.
- **Which block phase a copy is the store of**: the phase of the wait that completes it.
  The copy of iteration `t` is the store of the first phase of iteration `t + 1`, and the
  last one of the phase after the loop. For the phases in which a copy is in flight the
  kernel promises nothing about its cell; no thread may load the cell there, which is
  checked as before.
- **At the head of an iteration**, what the copy in flight carries: in the first iteration
  it is the copy issued before the loop, in every other the copy of the iteration before.
  The expansion states today that these copies are in flight there; it adds the value.
- **After a wait**, the copies it completed are the stores of the thread, and before the
  barrier the thread leaves in each cell what the kernel said for that phase.
- **At a load after the barrier**, the thread whose copy staged the cell, from the index
  of the load as today, and which copy that was: the one issued before the loop in the
  first iteration, the one of the iteration before in every other. The load is then that
  cell of the source: `s[(thread_idx() + 1) % 64]` in iteration `t` is
  `x[t * 64 + (thread_idx() + 1) % 64]` as the device held it at the launch.

From there on nothing is new: Verus checks the author's invariant with that fact, and the
store after the loop stores what the invariant says of the local.

### The targets, and what is rejected

`TL1` is that kernel with all of the above written by hand into what the expansion writes
for it today. It verifies against the model as it is: 33 functions, under six seeds of the
solver; the body of the kernel takes 1.0 to 1.4 units of the solver (the usual limit is 10)
and the host less than 0.1.

`TL2` is the loop with the tile fetched in the iteration that uses it, as `KM26` has it:

```rust
for t in 0..n
    invariant
        acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
{
    cp_async(&s[thread_idx()], &x[t * 64 + thread_idx()]);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
    sync_threads();
}
```

The copy is the store of the first block phase of its own iteration, and the load after
the barrier has one copy to name. 28 functions, under six seeds; the body takes 0.2 to 0.4
units and the host less than 0.1.

`TLN1` is a kernel that fetches tile `t` again where it should fetch tile `t + 1`. All that
the expansion derives follows the code, so it says that the load of iteration `t + 1` is a
cell of tile `t`. The author's invariant is rejected at the end of the iteration.

`TLN2` is the right kernel with an expansion that says of a copy another value than it
carries (a cell of tile `t` for the copy of iteration `t`). The model rejects the barrier
after the wait: the thread leaves in its cell a value that the kernel did not promise for
that phase. A wrong statement of the expansion about a copy cannot reach the host.

### What is to be built

- The two refusals above are lifted for a copy whose wait is found for every iteration: in
  the same iteration (`TL2`, `KM26`), in the next one or after the loop (`TL1`, `KC46`).
- The copies of the real loop are loops of copies of 16 bytes, some under a condition. What
  a thread has in flight after such a loop is stated today with the source and the value of
  each copy, and at the head of an iteration of the loop over the tiles without the value
  (RFC 0014). This stage adds the value there, as a function of the iteration of the loop
  over the tiles that issued the copies. Not in the targets.
- An iteration that fetches ahead is verified in stretches (RFC 0014). The statement at the
  start and at the end of a stretch then also says what each copy in flight carries and
  what is known of the locals. Not in the targets, which are small enough to be verified
  in one piece.
- `KC46` and `KC49` get hosts that learn what the loop computed. The rejected cases of
  stage 2 of RFC 0014 stay as they are.

The source of a copy has to be a buffer that the kernel has no store to, as for every copy
whose value is followed today.

## Stage 2: the product on the tile of an iteration

The loop over the tiles accumulates a product: `acc = mma_bf16(acc, a, b)`, with the
registers `a` and `b` loaded from the tile of the iteration (`KM26`, `KM31`).

Two probes, which are not cases of the suite, say where this stands. An accumulator over
the iterations of a loop with barriers is followed today if its registers are loaded
straight from buffers that the kernel has no store to, at cells that move with the
iteration. It is not followed if a register is loaded from an array that the iteration
staged, whether by plain stores or by copies.

So stage 2 is one step: a register loaded from the tile is what the copy of that iteration
carried, by the statement of stage 1 at the load. The host then learns an element of the
result as the steps of the device's function one after the other, one for each tile, each
on a row of the source or of zeros (as `KM28` has it for the steps over one tile).

There is no target for this stage. It is the first thing to write for it, with the kernel
of `KM26`.

## Stage 3: a register that is changed between two products

The real loop does more than accumulate. Between the product of one tile and that of the
next it scales the accumulator by a factor for each row, and it keeps a running maximum and
a running sum for each row, which lanes exchange by shuffles.

A probe: a register that is assigned from the elements of a product, each multiplied by a
constant, and is then the accumulator of the next product, is not followed today.

For a scalar kept over the iterations the author states an invariant `local == e`, and the
running maximum and sum are such locals. For a register the same is needed: what each of
its four elements holds at the head of an iteration, in terms of the row and the column of
the matrix that the lane holds there. How the author writes that is a question of the
syntax: as the existing form with a register on the right (`o == [e0, e1, e2, e3]`), one
clause for each element (`o[0] == e0`), or one clause for all four. The proof that an
iteration keeps it needs a lemma of the author about the elements of the product, of the
kind that the hosts of the tensor cases have today, and a place in the body to call it.

None of this is tried beyond the probe. This stage needs a target before anything is
proposed about its syntax, and that target is the kernel of stage 2 with the scaling and
the running maximum added.

## The decisions

1. **The tile is derived, or stated by the author.** Proposed: derived, as above. The
   author writes the invariant about the locals and nothing about the tile; no syntax is
   added. The other way is a statement of the author about the tile ("after this barrier,
   cell `i` of `s` holds cell `t * 64 + i` of `x`"), which the expansion would check where
   it derives today. It does not spare the expansion the work: to check the statement it
   still has to find the thread and the copy that staged the cell. It would be the way for
   a layout that the expansion cannot invert, such as the swizzled one, and can be added
   for that later.
2. **Stage 1 is built now, or after the targets of all three stages exist.** Proposed: now.
   It stands on its own (the kernels of `KC46` and `KC49` get their values), and stages 2
   and 3 are stated on top of it. Their targets are written before they are built, and
   stage 3 comes back with a question about its syntax.

## Not in this RFC

- A tile that two nested loops fetched, read at a row that is computed (`KM30`): the copy
  that staged a cell is found only where the iteration is a constant.
- The swizzled layout of a tile, `ldmatrix`, half precision (RFC 0014 lists them).
- What a store to a buffer argument inside the loop over the tiles leaves. It is not
  derived, and is left to an `ensures` of the author, as today. The kernel stores its output
  after the loop.
- What the exponential and the division at the end compute. They are named, not computed,
  as every operation on floats is; the host learns which operations were applied to which
  elements, in which order.
