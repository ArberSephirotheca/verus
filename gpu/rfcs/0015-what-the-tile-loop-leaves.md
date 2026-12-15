# RFC 0015: what the loop over the tiles leaves

Status: accepted by the maintainer (2026-12-12), with both decisions as proposed: what a
tile holds is derived by the expansion, and stage 1 is built before the targets of stages 2
and 3 exist. Stage 1 is built (cases `KC51` to `KC56`; "What is built" below says how, and
where it differs from what was proposed; the maintainer accepted those differences the same
day). Nothing in the trusted model changed, and stage 1 added no syntax. Its two targets
written by hand and two rejected variants are items of the model (`TL1`, `TL2`, `TLN1`,
`TLN2` in `gpu/tests/model/tile_loop`). Stage 2 is built as well, after its target and two
rejected variants there (`TL3`, `TLN3`, `TLN4`): cases `KM26`, `KM32` to `KM37` and `KC57`
to `KC59`, again with nothing changed in the trusted model and no syntax added; "What is
built" under stage 2 says how, and where it differs from the target. Three differences
were reported; the maintainer accepted two of them and asked for the third to go
(2026-12-13), and the expansion now has the target's one lemma about any cell of a tile
where it had a lemma for each load. The product on a tile that is fetched one round ahead,
which the target of stage 2 left out, is built as well, next at the maintainer's word and
without a target of its own written by hand (cases `KM31`, `KM38` to `KM40`). Stage 3 has
its target (`TL4`, with the rejected variants `TLN5` to `TLN7`); the maintainer answered
its three decisions as recommended (2026-12-13), and it is built: cases `KM41` to `KM46`
and `KFP22` to `KFP24`, and `KM16` is followed where it was not. Again nothing changed in
the trusted model and no syntax was added. Since then (2026-12-15) the operands of a
round's product may be made of what the loop carries, which is the kernel's whole round
(`KM49` to `KM52`). "What is built" under stage 3 says how, what is not followed, and where
it differs from the target.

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

## What was proved of such a loop before stage 1

That it is safe: no data race, no access to a cell of a copy in flight, every lane of a warp
at each `mma.sync` (`KC46`, the loop above with sums in place of the products; `KM26` and
`KM31` with products). What it leaves was not derived. The launch of such a kernel said
nothing about the buffers the kernel stores to, for one of two reasons that the expansion
gave by name:

- a copy is issued and completed in a loop with barriers (`KM26`);
- a copy issued in one iteration is completed in the next, so a block phase goes on across
  the head of an iteration (`KC46`, `KM31`).

The same loop with the tile staged by plain stores was followed (`KV21`):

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
the wait. The expansion stated before where the copies are in flight. For the values it
adds:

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
  The expansion stated before that these copies are in flight there; it adds the value.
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

`TL1` is that kernel with all of the above written by hand into what the expansion wrote
for it before stage 1. It verifies against the model as it is: 33 functions, under six seeds of the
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

### What is built

The cases, in `gpu/tests/kernels/copies`. In each the host uploads a few cells and learns a
number. Costs are in units of the solver under six seeds; the limit is 10, and 30 for the
body and the stretches of a kernel with a loop of copies.

| case | the loop | functions | the body | a stretch |
|---|---|---|---|---|
| `KC51` | the tile is fetched in the iteration that uses it (`TL2`) | 29 | 0.3 to 0.4 | |
| `KC52` | the tile is fetched one iteration ahead (`TL1`, the kernel above) | 34 | 1.0 to 1.4 | |
| `KC53` | `KC49` with an invariant: two arrays in turn, a row by a loop of copies of 16 bytes | 114 | 1.8 to 2.2 | 4.7 to 8.9 |
| `KC54` | `KC46` with an invariant: keys and values, one group ahead of the work (`cp_async_wait(1)`) | 157 | 8.0 to 12.4 | at most 2.4 |

`KC55` is `TLN1` in the kernel syntax: the same tile fetched again, rejected at the author's
invariant. `KC56` is a host that claims another number. `TLN2` is a lie of
`gpu/tools/tamper.py` (`copy-carries-another-tile`): the expansion of `KC55` is edited to
say that the copy carried a cell of the next tile, which is what the author's invariant
needs; the model rejects the barrier after each wait that completes such a copy.

How the expansion does it, where that is more than the list above says:

- **The block phase of a copy is counted by the iteration that issued it.** The copy of
  iteration `t` is completed by a wait of iteration `t + 1`, and the one of the last
  iteration by the wait after the loop. Counted from the iteration that issued the copy,
  that is the same block phase in `KC52` (the block has passed as many barriers either
  way), and the kernel's promise for the copy names that one phase. Where the two waits are
  in different phases (the values of `KC54`: two barriers later in the next iteration, none
  later after the loop), the promise names the phase by cases. The footprint of a copy, the
  phases in which it is in flight, is stated as before.
- **A clause of the contract may say that the loop runs.** The copy before the loop of
  `KC53` is completed only by a wait in the loop. `1 <= n` in `requires` says that there is
  one. Only a clause that compares scalar arguments and constants is used for this, and
  only for this.
- **What a cell holds is stated at the load.** For a kernel without copies in its rounds
  the expansion states once what every cell of an array holds in every block phase. With a
  copy in the rounds it states, at each load, which stores can have been the store of the
  block phase before to the cell of that load: the copy before the loop, if the phase
  before is the one it is completed in, and the copy of the iteration before; the thread
  from the index of the load; for a copy of 16 bytes in a loop, the iteration of that loop
  and the cell among the four. Each is a case with the value that the copy carried. If
  every store to the array is among the cases or in another phase, the last case is that
  nobody stored to the cell. The one statement for every block phase is not made of such
  an array, and it is what `at(s, p)[i]` in a proof of the author stands on (RFC 0007); no
  case needs that of a tile.
- **No other lane of the warp stores to the cell of a load.** The model gives a load the
  value that the phase before left only then. A copy is declared in every warp phase, so
  for a kernel with copies this is a statement about the cells and the phases of all of
  them. At a load of such an array the expansion shows it by the kernel's race proof. Left
  to the solver, the stretch of `KC53` with the loads took 2.6 to more than 100 units,
  depending on the seed; it takes 1.4 to 2.2 now.
- **A stretch says what is known of the values.** An iteration that fetches ahead is
  verified in stretches (RFC 0014). The statement at the start and at the end of a stretch
  now has what each copy in flight carries, what each local holds, and what the loads of
  the stretch found.
- **The loop over the tiles is verified on its own**, in a kernel whose values are followed
  and whose iteration is in stretches: from its invariants, without what the body said of
  the copies before the loop. With all of that in one query the body of `KC54` took 16 to
  26 units under three seeds.

What differs from what was proposed, and what is refused:

- `KC46` and `KC49` are kept as they are, without an invariant and without a claim of the
  host: they are the cases of an iteration in stretches whose values are not followed.
  The hosts that learn what the loop computed are in `KC53` and `KC54`.
- Two stores to one shared array that may be completed in one block phase, at cells that
  the expansion does not tell apart, are not followed (`several-stores`). Two groups of
  copies to the two halves of one array, completed by one wait, are such a pair.
- A copy that is in flight over a whole iteration, and a wait under a condition, are
  refused by name as before (`async-long-flight`, `async-conditional`).
- The products (`KM26`, `KM31`) are stage 2. Until it was built they were checked and not
  followed: the store of the result is of a value that is not followed (`store-value`).

The source of a copy has to be a buffer that the kernel has no store to, as for every copy
whose value is followed.

## Stage 2: the product on the tile of an iteration

The loop over the tiles accumulates a product: `acc = mma_bf16(acc, a, b)`, with the
registers `a` and `b` loaded from the tile of the iteration (`KM26`, `KM31`).

Two probes, which are not cases of the suite, said where this stood before stage 2. An
accumulator over the iterations of a loop with barriers is followed if its registers are
loaded straight from buffers that the kernel has no store to, at cells that move with the
iteration. It was not followed if a register is loaded from an array that the iteration
staged, whether by plain stores or by copies; staged by copies of the same iteration, it
is now.

The target is `TL3`: the kernel of `KM26` as its author writes it today, without an
invariant, and a host that claims element (9, 3) of the result after two tiles, the
product on tile 1 accumulated on the product on tile 0. The file is put together from
what the expansion wrote before stage 2 for three kernels (its header says which part is
from which), and from what is written by hand. What is written by hand is what stage 2 had
to make the expansion write. It is three things, none of them in the trusted model and
none in the syntax:

1. **What every cell of the tile holds.** Stage 1 states at a load which copy staged the
   cell. Of a copy of 16 bytes it finds the cell among the four only where that is the
   same for every thread (`sk[8 * ((thread_idx() + 1) % 8) + 5]` in `KC54`: the second
   cell of a copy). A lane of the product loads `sq[g * 8 + t]` and three more, with
   `g = thread_idx() / 4` and `t = thread_idx() % 4`: cell `t` of the copy of thread `2g`.
   Of such a load the expansion stated nothing. The kernel was still reported as
   followed, and an invariant of the author about what was loaded failed at the end of the
   loop body with no reason given (a probe: the copies and the loads of `KM26` with a sum
   in the place of the product). The target has one lemma for the whole tile, `sq_holds`:
   once the barrier of round `r` is passed, cell `i` holds cell `128 * r + i` of `q`, for
   every `i`, by the cases of `i % 4` and the copy of thread `i / 4`. A load then needs
   that lemma, and that no other lane stores to its cell (`sq_quiet`, by the kernel's race
   proof as in stage 1).
2. **The registers of the product.** With the four loads known, the registers are those of
   the same kernel with the fragment loaded from `q` itself, which the expansion follows
   today. The functions of the product, the invariant about the accumulator and the
   postcondition of the launch are those of that kernel, unchanged.
3. **The round in two functions.** With the round in one function the target verifies, but
   its body takes 4.6 to 11.6 units of the solver under six seeds, and 45,589
   instantiations of quantifiers where `gpu/x step quant` allows a body 35,000. Most of
   them are about the copies in flight, and they multiply with what the product adds: the
   body of `KM26` as it was expanded before stage 2, with the copies and a product that
   was not followed, took 16,976, and the body of the kernel that loads from `q` itself
   2,242.
   The target cuts the round at its first barrier, as the expansion cuts a round that has
   copies in flight around it (RFC 0014): the copies up to the barrier are one function
   (1,938 instantiations, 0.3 units), the loads and the product up to the second barrier
   another (1,452, and 2.6 to 4.8), and the body calls them (1,000, and 0.5 to 0.8).

`TLN3` is the kernel of `TL3` with an expansion that says of every copy the tile after the
one it fetches, in the values of the copies, in `sq_holds`, at the loads and in the
registers of the product alike. Every lemma of it verifies, and so does its host, which
concludes that `s` holds the products on tiles 1 and 2 where the kernel fetched tiles 0
and 1. The model rejects it at the first barrier of a round: a copy carried another value
than the kernel promised for it. `TLN4` is `TL3` with a host that claims the product on
tile 0 twice.

Not in the target: the tile fetched ahead of the product, with zeros beyond the last tile
(`KM31`). Its copies are those of `KC54`, whose values stage 1 follows, and its rounds are
in stretches already; it is to follow from the same three things. It is built ("A tile
fetched one round ahead" below), with cases of the suite in the place of a target.

### What is built

The cases. Costs are in units of the solver under six seeds; the limit is 10, 30 for a
stretch, and 50 for the body of a kernel with a product on what copies staged.

| case | the loop | functions | the body | the costliest stretch |
|---|---|---|---|---|
| `KM26` | the product on the tile of the round (`TL3`); the host learns element (9, 3) after two tiles | 100 | 0.6 to 0.9 | 2.5 to 9.1 |
| `KC57` | the copies of `KM26` and two of its loads, with a sum in the place of the product | 57 | 0.1 to 0.3 | 0.3 to 0.7 |
| `KC58` | `KC57` with the tile fetched one round ahead of the loads | 100 | 0.5 to 0.7 | 0.4 to 0.7 |
| `KM38` | `KM26` with the tile fetched one round ahead of the product; the host learns the same element | 151 | 1.2 to 1.8 | 2.5 to 6.2 |
| `KM31` | two tiles, keys and values, each fetched one round ahead by a loop of copies and each multiplied, with the copies of the one in flight while the other is multiplied and zeros beyond the last tile; the host learns element (9, 3) of both results | 288 | 12.6 to 16.9 | 5.6 to 10.4 |

`KM32` is `TLN4` in the kernel syntax. `KM33` is a kernel that fetches tile 0 in every
round. Nothing in it races; the launch says the product on tile 0 twice, which its host
states, and what the host of `KM26` expects is rejected at the claim. `TLN3` is a lie of
`gpu/tools/tamper.py` (`product-on-another-tile`): the expansion of `KM33` is edited to say
of the copies of round `r` a cell of tile `r`, in what a copy carries, in the lemma about
a cell of the tile, at the loads and in the words of the product alike; the model rejects
the first barrier of a round. `KM39` is `KM38` with a host that claims the tiles that the
rounds fetch, one too far, and `KM40` a kernel whose rounds fetch their own tile again
where they are to fetch the next: both are rejected at the host's claim.

How the expansion does it, and where that differs from the target:

- **One lemma for the tile, as the target has.** Where the copies that the threads of the
  block issue at a statement lie side by side, and their sources do too (thread `t` copies
  to the cells from `first + 4 * t` on what the cells of the source from
  `src_first + 4 * t` on hold), the kernel has one lemma about any cell of what they
  stage, named after the write site of the copy (`tile_6` in `KM26`, the target's
  `sq_holds`): once the block has left the block phase of the copies, cell `i` holds cell
  `src_first + (i - first)` of the source, for every `i` from `first` to
  `first + 4 * block_dim()`, by the cases of `(i - first) % 4` and the copy of thread
  `(i - first) / 4`. A load from the tile, in a product or outside one (`KC57`), uses it
  at its own cell, and has to show that its cell is one of the tile: a comparison. The
  first expansion of this stage had a lemma for each load instead (`mma_0_from_0` to
  `mma_0_from_3`), each with the same four cases, about the cell that the thread loads
  there. The tile may start at any cell of its array (`KM34`); the copies may be outside
  every loop (`KM35`, a lemma without an iteration) and of one cell (`KM36`, no cases). A
  register loaded from a cell beyond the tile is rejected at the load (`KM37`).
- **Where the copies stage no such tile, a load keeps a lemma of its own.** That is a
  copy under a condition, a copy in a loop without barriers, copies that leave cells
  between them (`KM28`), a copy with a source size, which leaves zeros where it does not
  take its source (`KM20`), and copies whose sources do not lie as they do. The lemma of
  the load names the thread of the copy and the cell among its four from the index of the
  load, as before; a lemma about any cell of such a tile would ask the load for a quotient
  and a remainder of its index where this one asks for a comparison.
- **Said at the load.** After each load the body has that the block phase of the copy is
  over, that no other lane stores to the cell (by the kernel's race proof, one lemma for
  the array: `undisturbed__sq`), the lemma of the tile at the cell, and what was loaded as
  one value. The proof at the instruction then has four known registers.
- **Three stretches, not two.** The expansion cuts a round after its issue as well, as it
  cuts a round with copies in flight around it: the issue; the commit, the wait and the
  first barrier; the loads, the product and the second barrier. A stretch says at its
  start and at its end what each element of the accumulator holds, as a function of the
  round, and what each copy in flight carries. The loop is verified on its own, from its
  invariants, which include what the locals that a round does not assign hold.
- **A round that issues copies of 16 bytes is in stretches with or without a product.**
  Each such copy is four copies in flight. This is `KC57`, and it changed one earlier case:
  the body of `KC31` took 1.9 to 2.7 units in one query, and no piece of it takes more
  than 0.5 now.
- **The gap of stage 1 is closed for both kinds of loop.** Where the copy is of the same
  round, a load of a cell that depends on the thread has the lemma of the tile (`KC57`),
  or one of its own where the copies stage no tile. Where the
  copy is of the round before, or before the loop, and the two carry one tile for the
  round that loads it, the load has the same lemma with the two copies as cases (`KC58`,
  next bullet); where they do not, it is stated by cases as in stage 1, and every cell of
  the copy that the index names is a case.
- **A tile fetched one round ahead.** The store of the block phase before a load is then a
  copy that the round before issued and a wait of this round ends, and in the first round
  a copy from before the loop. The two are followed where they are alike: they name the
  same thread and the same cell of its copy for the cell of the load, and what the copy
  of a round carries is, for the round before the first, what the copy before the loop
  carries. A word is then one value in every round, as it is where the round fetches its
  own tile, and the lemma about the cell (of the tile in `KM38` and `KC58`, of the load in
  `KM31`) has two cases: the first round by the copy before the loop, any other by the
  copy of the round before. A copy that takes its source only while a tile follows
  (`cp_async16_zfill(.., r + 1 < tiles)`, the values of `KM31`) took the source of every
  tile that a round loads, by the bounds of the loop, and no word is a choice between a
  cell and zero. The walk of the body meets a load before the copy that the same round
  issues after it, and has the wait that ends a copy only at its end; for a kernel with a
  copy that crosses rounds the values are walked twice, the second time with the accesses
  and the copies of the first.
- **A stretch that does nothing to the copies says that they are the same.** While the
  warp of `KM31` multiplies the keys, the copies of the values are in flight. The stretch
  with that product issues no copy, commits none and waits for none. Told what each copy
  in flight carries, saying it again after its barrier and at its end, it took 5.8 to
  25.6 units under six seeds, of a limit of 30. It is now told which copies are in flight
  and not what they carry, and says at its end that the copies in flight are those of its
  start; the iteration, which calls it, has the full statement from the stretch before
  and says after each call that the thread and the launch are those of the entry. So it
  takes 5.6 to 10.4. This changed two cases of stage 1 (`KC53`, `KC54`, in the table
  above).
- **One proof in the launch for the cells of a buffer.** The launch showed each clause of
  its postcondition on its own, and took what the model says of a block once for each.
  The solver then matched the model's statements about the memory of the device against
  the cells of every clause: with two results of four cells each, the launch of `KM31`
  took 1,992 instantiations of quantifiers, over the budget of `gpu/x step quant` for a
  generated function (1,600). The clauses about the cells of one buffer that a thread
  stores to are now shown together, and that launch takes 300.

`gpu/x step quant` finds every query of these cases within its budget. For `KM26` the
stretch with the loads and the product takes 1,096 instantiations of quantifiers, the body
818, and the stretch with the issue 360. With the tile fetched one round ahead the body
takes more, of its budget of 35,000: 7,108 for `KM38`, where the costliest stretch takes
1,068, and 17,828 for `KM31`, where it takes 3,420.

What is not followed:

- A tile fetched ahead where the copy before the loop and the copies of the rounds are
  not alike: `KM40` is checked, and its launch says nothing of the result. The same holds
  of a word staged by a copy with a source size whose condition the bounds of the loop do
  not decide for the rounds that load it (a unit test of the expansion, no case). A copy
  in flight over a whole round is refused by name, as before.
- A load under a condition of a cell that depends on the thread gets no lemma. It is
  stated by cases, as in stage 1, and what a stretch says of a load under a condition is
  under that condition (`KC59`; it was said of every thread before, which a thread that
  does not load cannot show).

## Stage 3: a register that is changed between two products

The real loop does more than accumulate. Between the product of one tile and that of the
next it scales the accumulator by a factor for each row, and it keeps a running maximum and
a running sum for each row, which lanes exchange by shuffles.

Neither was followed before this stage. A register that is assigned between two products
of a loop was checked and not followed (`KM16`). What a shuffle gives a lane was followed
nowhere: the model has an invariant of the kernel for the operand of a shuffle, as it has
one for the words of a product, and the expansion left it `true`.

Stage 3 is built, after its target: "What is built" below.

### The target

`TL4` (`gpu/tests/model/tile_loop`) is the kernel of `TL3` with a running maximum and a
factor for each of the two rows that a lane holds elements of:

```rust
    let mut m0: f32 = uint_as_float(0xff80_0000);  // minus infinity
    let mut m1: f32 = uint_as_float(0xff80_0000);
    for r in 0..tiles {
        // the tile of the round: copies of 16 bytes, the wait, a barrier, as in TL3
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        let mut n0 = acc[0].max(acc[1]);
        let mut n1 = acc[2].max(acc[3]);
        n0 = n0.max(shfl_xor(n0, 1));
        n0 = n0.max(shfl_xor(n0, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
        sync_threads();
    }
```

The kernel syntax takes this kernel as it is, and verifies it for races and for the
schedule of the warp. The target is what its expansion is to say about values. It verifies
against the model, with nothing of the model changed: 132 functions, the costliest the
stretch with the product at 1.5 to 5.0 units of the solver under six seeds, of a limit of
30, and 3,226 instantiations of quantifiers.

The host of the target learns element (9, 3) of the result as an element of a matrix that
the author defines: before tile `n`, element (i, j) is what the product on the tile before
left there, multiplied by `fexp2(fsub(mx(n - 1), mx(n)))`, where `mx` is the running
maximum of row i.

What the target has that the expansion did not write before this stage:

1. **A function for every local that a round assigns and a later round reads.** `m0_at`
   and `m1_at` say what `m0` and `m1` of a lane hold at the head of a round. They are made
   as `mma_0_acc` is made today for the accumulator: the value before the loop, then the
   right side of the last assignment of a round with every local replaced by what it holds
   in the round before. `mma_0_acc` is made the same way and is now the fragment by the
   factor. The loop has them as its invariant; the author writes none.
2. **A function for what a lane supplies to each shuffle** (`shfl_0` to `shfl_3`), and the
   kernel's invariant for the operand of a shuffle saying that every lane supplies it.
   What a shuffle gives a lane is then that function at the lane that the shuffle names.
   A lane shows the invariant of its own operand at each shuffle, as it shows `mma_inv` of
   its own words at a product.
3. **Folded functions and lemmas that open them.** With these functions open, as
   `mma_0_acc` is today, the stretch with the product took 15.4 to 97.5 units under four
   seeds when verified on its own. Folded, it takes 2.2 to 3.5 so. Four lemmas open them
   by one step each (`mma_0_acc_is`, `mma_0_frag_is`, `m_at_is`, `shfl_is`). They take a
   buffer as a function of the cell, as the functions do, so the author's lemma calls
   them too and has no `reveal`.

Three variants are rejected. In `TLN5` the expansion takes the operand of the second
shuffle of `n0` to be the operand of the first; its story agrees with itself for the
lanes that read, and the model refuses it at the lane's own second shuffle, where the
lane cannot show the invariant of what it supplies. In `TLN6` the host claims the products
without the factors. `TLN7` is under "What the target found".

### What the author writes

The kernel, and no invariant. Outside the kernel, as the hosts of the tensor cases do
today for one element, the author says what the result is as a matrix and shows that the
registers of the lanes are that matrix. In the target this is some 350 lines: about 70 for
the matrix (`o`, `d`, `row_max`, `mx`), 245 for the lemmas and 35 for the host. The lemmas
are by induction on the tiles and say, for a lane, what each of the generated functions is
in terms of the matrix; none takes more than 3.3 units under six seeds.

### What the target found

- **The four lanes of a row do not hold one maximum.** A lane takes the maximum of its
  own two elements, then of that and its neighbour's, then of that and what the lane two
  further has. The four lanes of a row so take the maximum of the same eight elements in
  four orders. The model names the device's maximum and assumes no law of it, so it does
  not show the four results equal, and the factor of an element is the one of the lane
  that holds it: `row_max` and `mx` of the target have the lane as an argument. An author
  who writes one maximum for a row is refused in the lemma that a round keeps it
  (`TLN7`).
- **Folding `mma_0_acc` is what made the stretch cheap.** With the new functions folded
  and `mma_0_acc` open, as it is today, the stretch took 5.6 to 25.5 units under four
  seeds; with it folded too, 2.0 to 3.3 (both with an earlier form of the lemmas). Whether
  the cases of today gain as much is not measured: the stretch of `KM26` with the product
  takes 2.5 to 9.1 units under six seeds.
- **A place in the body for a lemma of the author is not needed**, nor a clause about a
  register, as long as the functions of the locals are derived.

### What is built

The expansion writes what the target has. Its functions and lemmas have the target's names
and statements, and the author's part of the target verifies against the expansion of the
kernel word for word (`KM41`): 132 functions, the costliest the stretch with the product at
2.1 to 4.7 units of the solver under six seeds, of a limit of 30.

**Which loops.** A `for` loop over a range that is in no other loop and whose rounds all
execute the same barriers and collectives, at least one: the loops in which an accumulator
is followed since RFC 0012. One loop of a kernel is followed so, the first that carries
something.

**What a loop carries.**

- A float that the loop assigns and that holds a known value before the loop. A float that
  an invariant of the author states (`local == e`) stays the author's.
- A register that one statement of the loop, `r = mma_bf16(c, a, b);`, accumulates into,
  where `c` is the register or is made of it. The round may assign the register, or
  elements of it, before the statement and after it, also under a condition: `c` may be
  what was accumulated so far, rescaled. A and B may be made of what the loop carries and
  of what the shuffles of the round give: the weights of a round relative to the maximum
  that the round has found. (As first built, the round could assign the register only
  after its product, and A and B were values of the round alone.)

The body is walked with every such local holding its function of the round, and what the
local holds where the walk ends is the function of the next round. A local of which the
walk loses track is dropped, and the walk is made again without it. The functions take
what the values mention: buffers as functions of the cell, and parameters.

**Shuffles.** `shfl_xor` of a float by a literal mask below 32, among what every thread
executes in every round. From the shuffle on, what the thread supplied is known as
`shfl_N` of the round and the thread, and what the thread is given is `shfl_N` of the lane
that the mask names. `N` counts the shuffles of the kernel in the order of the text. The
kernel's `operand_inv` says `shfl_N` of every lane at the position of the shuffle in the
schedule of the warp. The thread shows it of its own operand before the call, which is the
model's obligation `operand-inv`, and the model gives it of the other lane.

A shuffle is followed only where the kernel says, without a proof, that the block is made
of complete warps: a clause of its contract is `block_dim() == N` for a literal multiple of
32, or `block_dim() % 32 == 0`, or the loop has a multiply-accumulate among its statements,
which the model accepts of a complete warp only. A lane of a short warp may name a lane
that is no thread of the block, and the model says nothing of what it is then given.
Without such a clause the kernel is checked as before and its values are not followed
(`KFP24`), so that a kernel which verified before this stage still does.

**In the body.** The loop has `local == K::local_at(.., r, tid)` for every float as an
invariant, and the four elements of every register. The lemmas that unfold a round are
called before the loop and at the head of a round, and at the start of every stretch where
the round is verified in stretches. Before a product whose operands are made of what the
loop carries, two more say what the thread supplies (`mma_N_ab_is`, `mma_N_held_is`). At the
product the result is shown to be the lane's fragment (`mma_N_frag_d`), where an accumulator
of RFC 0012 has `mma_N_carried`.

**The cases.**

- `KM41` is the kernel of `TL4` with the author's part of the target. `KM42` has the host
  of `TLN6`, which claims the products without the factors, and `KM43` the author of
  `TLN7`, who takes one maximum for the four lanes of a row. Both are rejected where the
  variants of the target are.
- `KM44` is `KM41` with the tile fetched one round ahead, as in `KM38`: the loop of the
  real kernel with one tile in flight. The author's part is that of `KM41`; 183 functions,
  the stretch with the product at 2.5 to 4.3 units under six seeds. Two lemmas of the
  author say more of their steps than in `KM41`: as they are there they verified here too,
  but at a cost that varied with the seed (`fragment` 0.1 to 6.9 units and `a_row` 0.8 to
  5.2, of a limit of 10), and as they are here they take 0.6 at most.
- `KM16`, where an element is halved after each product, is followed, and has a host now.
  `KM45` scales a register by a constant and by a parameter. `KM46` has two registers, one
  of which takes from the other in every round.
- `KFP22` has a float and a shuffle and no product, in two warps; its host learns which
  lane the shuffle read. `KFP23` is its host claiming another lane, rejected at the claim.
  Both have a CUDA twin, and the reference agrees that they are free of races.
- `TLN5`, an expansion that lies about what a lane supplies, has no case of its own: a
  case cannot make the expansion lie. The experiment `shuffle-states-another-lane` of
  `gpu/tools/tamper.py` does it to `KFP23`, so that the host's wrong claim would hold, and
  is rejected by `operand-inv`.
- `KM49` is the whole round of the kernel this port aims at first, over a tile: the scores
  of the tile, the running maximum that the lanes of a row agree on, the output so far
  rescaled to the new maximum, the weights relative to it, their running sum, the product
  of the weights with the values of the tile, and after the loop the division by the sum.
  The launch says each element with the maximum and the sum as the lane that stores it has
  computed them, and the host learns element (9, 3) after two tiles in terms of the
  scores. `KM50` takes the weights relative to the maximum of the round before, and the
  host of `KM51` claims the sum of another lane; both are rejected.
- `KM52` has two registers without a local besides: one is halved in an element before its
  product takes it, and the other feeds the A of its own product. The experiment
  `weights-of-the-new-maximum` makes the expansion say of `KM50` what its author meant,
  and is rejected by `operand-inv`.

**What is not followed**, and is checked as before:

- a second loop of a kernel that carries something, a loop inside another, and a loop
  without a barrier or a collective, where a local that the loop changes is stated by the
  author's invariant, as before;
- a shuffle that names a lane by its number (`shfl`), a shuffle by a mask that is not a
  literal, a shuffle of an integer, and a shuffle outside a loop that carries (`KFP17`);
- a register whose product is bound to another name (`let x = mma_bf16(r, a, b);`);
- a product that accumulates into nothing, whose operands are made of what the loop
  carries;
- a local that is not a float.

**Where it differs from the target.**

1. *Complete warps.* The target has a block of 32 threads and does not ask the question.
   The clause above is new, and is the one thing here that an author can see without
   reading the expansion: a kernel whose contract bounds the block otherwise
   (`block_dim() <= 64`) is not followed through a shuffle, though it may be launched with
   complete warps only. The other way is to follow always and to reject a kernel whose
   block may have a short warp; that would reject kernels that verify today.
2. *Folding.* `mma_N_acc` is folded in a loop that carries more than accumulators, as in
   the target, and stays open where a loop only accumulates, so that the cases of RFC 0012
   and of stages 1 and 2 are as they were. An author's lemma about a register so opens
   `mma_N_acc` by its definition in the one kind of loop and by `mma_N_acc_is` in the
   other.
3. *Where the lemmas are called.* The target calls the lemmas that unfold a round in the
   stretch that needs them. The expansion calls them at the start of every stretch of the
   round.
4. *The order of the recursion.* The functions of a loop are one group, defined by
   recursion on the round, and the second component of `decreases` orders them within a
   round. The expansion orders them otherwise than the target (floats, registers, and then
   the products and the shuffles as the round meets them). No statement depends on it.

### The decisions of stage 3

All three were answered as recommended (2026-12-13): the functions are derived, they have
the names of the target, and the model says nothing new about the device's maximum.

1. **The functions of the locals are derived, or stated by the author.** Recommended:
   derived, as in the target. No syntax is added, and the kernel reads as its CUDA text.
   The other way is an invariant of the author about each local and about the register
   (`m0 == e`, and a new form for the four elements of `acc`), with a place in the body
   for the author's lemma that an iteration keeps it. It puts the matrix into the kernel,
   and it needs that syntax and that place. An invariant `local == e` of the author stays
   what it is today where the expansion cannot derive.
2. **The names of the derived functions.** An author's lemma names them, so they are part
   of what a user sees. The target has `K::m0_at(.., v, tid)` for a local `m0` at the head
   of the iteration `v`, and `K::shfl_N(.., v, tid)` for the operand of the shuffle
   numbered `N` in the order of the text, beside today's `K::mma_N_acc`; the lemmas that
   open them are `K::m_at_is`, `K::shfl_is`, `K::mma_N_acc_is`, `K::mma_N_frag_is`.
3. **Whether the model is to say that the device's maximum commutes and associates.** Not
   proposed here: it would be an addition to the trusted model, to be read from the
   instruction set's text and probed on a device first, as the BF16 conversions were.
   Without it a result is stated with the lane's order of the maximum, as in the target.
   With it the four lanes of a row would hold one value, and the matrix of an author
   would have one maximum for a row.

## The decisions

1. **The tile is derived, or stated by the author.** Decided: derived, as above. The
   author writes the invariant about the locals and nothing about the tile; no syntax is
   added. The other way is a statement of the author about the tile ("after this barrier,
   cell `i` of `s` holds cell `t * 64 + i` of `x`"), which the expansion would check where
   it derives today. It does not spare the expansion the work: to check the statement it
   still has to find the thread and the copy that staged the cell. It would be the way for
   a layout that the expansion cannot invert, such as the swizzled one, and can be added
   for that later.
2. **Stage 1 is built now, or after the targets of all three stages exist.** Decided: now.
   It stands on its own (the kernels of `KC46` and `KC49` get their values, as `KC54` and
   `KC53`), and stages 2 and 3 are stated on top of it. Their targets are written before they are built, and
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
