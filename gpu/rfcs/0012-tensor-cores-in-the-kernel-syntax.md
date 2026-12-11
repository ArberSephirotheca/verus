# RFC 0012: the tensor-core multiply-accumulate in the kernel syntax

Status: accepted by the maintainer (2026-12-10), with all six choices as proposed: a register
is a fixed-size array, the instruction is `mma_bf16(c, a, b)`, `launch` states an element of
a result as `NAME::mma_K_d(..)`, several stores of one thread to one buffer are followed
when the cells differ, the conversions between `f32` and BF16 enter the trusted model as
proposed and without a law, and BF16 is the only 16-bit format. The three stages are in the
expansion (`source/gpu_kernel`); the cases are `gpu/tests/kernels/tensor`,
`gpu/tests/kernels/bf16`, and `two_cells.rs` and `split_word.rs` of
`gpu/tests/kernels/values`, and the target that was written by hand for stage 1 is an item
of the model with its two rejected variants (`TS1`, `TSN1`, `TSN2`). The conversions are in
the model (`gpu/lib/gpu.rs`, `gpu/ASSUMPTIONS.md`), with their items in
`gpu/tests/model/bf16`. The maintainer confirmed the points where stages 1 and 2 differ from
the accepted text (2026-12-10); they are part of the description below. This file keeps what
is not built, and the points of stage 3 that the accepted text did not settle, which are the
maintainer's to confirm.

## What is built

One warp multiplies a 16 x 16 tile of queries by 8 keys and adds a 16 x 8 tile of floats.
The 16-bit elements are two to a cell (RFC 0011), so a row of 16 elements is 8 cells.

```rust
kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,   // 16 rows of 16 elements of 16 bits, two to a cell
        kt.len() == 64,   // 8 rows of 16 elements
        c.len() == 128,   // 16 rows of 8 floats
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}
```

The indices are PTX's layout of the fragments: lane `4 * g + t` holds, of A, the elements
`2t`, `2t + 1`, `2t + 8`, `2t + 9` of rows `g` and `g + 8`; of B, the same four elements of
column `g`; of C and of the result, columns `2t` and `2t + 1` of rows `g` and `g + 8`. A
column of B is a row of `kt`: the instruction takes A by rows and B by columns, which is how
a product of queries with transposed keys is fed.

What a lane receives depends on what the other 31 lanes supply. The host learns one element
of the result in terms of what it uploaded (`tensor/tile.rs`):

```rust
/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tile::mma_0_d(qm, km, cm, 0, 9, 3)
            == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), f32_of_bits(cm((9 * 8 + 3) as int))),
{
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
}

// in the host, which uploaded 3.0 to c[9 * 8 + 3]:
let ghost before = dev;
tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
assert(tile::s_cell(0, 5));                 // lane 5 holds element (9, 3)
let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
let ghost qm = |i: int| before.mem(q.id(), i);
let ghost km = |i: int| before.mem(kt.id(), i);
proof {
    element_9_3(qm, km, |i: int| before.mem(c.id(), i));
    lemma_f32_of_its_bits(3.0f32);
}
assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32));
```

As for every float operation (RFC 0008), the host learns which function of which values, not
a number: PTX leaves the order of the sixteen additions and their rounding open.

### What the author writes

- **A register of several words** is a fixed-size array of `u32` or `f32`: `[u32; 4]` for a
  lane's fragment of A, `[u32; 2]` for B, `[f32; 4]` for C and for the result. An array is a
  local of the thread like a `u32`: it is not a buffer, has no footprint and cannot race.
  The inference follows it element by element: an array literal, `[e; N]`, a copy of
  another register, an element read or assigned at a literal index (`d[0]`,
  `acc[1] = x`, `acc[1] += x` for floats), and what a branch leaves in it. An array used in
  another way (an index that is not a literal, a method) is accepted, and its elements are
  then values that the inference does not know. `[e; N]` is written out by the expansion as
  an array literal of N copies: the model allows a kernel the operations of the device only,
  and Rust's repeat expression is a function of `vstd` for Verus.
- **The instruction** is `mma_bf16(c, a, b)`, the model's name and its order of operands, and
  its result is the lane's fragment of `C + A * B`.
- **The contract** has to give complete warps (here `block_dim() == 32`): the model allows
  the instruction in a warp of 32 threads only (`tensor/short_warp.rs`).

Like a shuffle, the instruction is one event of the schedule of the warp (`WarpEv::Mma`), and
is refused under a condition that the lanes of a warp may take differently, and after a lane
may have left (`tensor/lane_guarded.rs`, `tensor/exit_before.rs`).

### What is checked, and what the host learns

Every kernel with the instruction is checked for safety: every lane of a complete warp
executes it at the same place of the schedule, and no access races. That holds wherever the
instruction is and whatever the registers hold (`tensor/looped_scaled.rs`).

The host learns an element of a result where the instruction says what every lane supplies.
It does when it is under conditions that every thread takes alike and the inference knows,
outside every loop or as the accumulator of a loop (below), and each of its ten words is a
value that a lane can state of another lane:

- a load from a buffer that no thread stores to, at an index of the lane,
- a parameter, a literal, and an operation on such values (`tensor/elements.rs`),
- an element of the result of an earlier instruction that says what every lane supplies,
  and a float computed from one (`tensor/chained.rs`),
- a load, in the first block phase, from a buffer argument that the kernel stores to: the
  cell as the block finds it when it starts, which for the host is the cell of the device
  before the launch (`tensor/in_place.rs`, which is `s += q * kt`),
- a load from a cell that has its value from a store of another thread in the block phase
  before (below).

Then the expansion has, for instruction `K` of the kernel:

1. **What every lane supplies.** `mma_K_word(BUFFERS, PARAMETERS, tid__, slot__)` is the word
   of thread `tid__` in register `slot__`, with the buffers as functions of the cell, so that
   the same text serves in the kernel (the cells as every thread of the launch loads them)
   and in `launch` (the cells of the device before). The kernel's `mma_inv` says that lane
   `lane` of warp `warp` supplies `mma_K_word(.., warp * 32 + lane, slot)`. Every lane
   proves that of its own ten words before the instruction and is given it of the other
   lanes afterwards: that is the rule of the model.
2. **What the device computes from it.** `mma_K_d(.., warp__, r__, j__)` is `mma_bf16_elem`
   of row r of A, column j of B and C[r][j] (`mma_K_a`, `mma_K_b`, `mma_K_c`), each element
   read from the lane and the register that hold it. One lemma per instruction
   (`mma_K_kept`) shows that the model's `mma_d` is `mma_K_d` once every lane kept
   `mma_inv`. If the generator had the layout wrong, this lemma would fail. (The layout in
   `mma_K_a` and `mma_K_b` is written with the register computed directly, not as the
   model's `i / 2` and `i % 2` of an element number: that is cheaper in a host's proof.)
3. **The values of the stores.** Element `e` of the result of the thread is `mma_K_d` at
   the row and the column that PTX gives the lane (`mma_row`, `mma_col` of the model). The
   promise of the phase and the postcondition of `launch` follow as for any stored float.

The names that the expansion owns in these functions and in the quantifiers of `launch` end
in `__` (`tid__`, `slot__`, `warp__`, `r__`, `j__`, `l__`), so that a parameter of the kernel
named `tid`, `warp`, `r`, `j` or `l` is not taken for one of them.

Otherwise the result is a value that the inference does not know: the kernel is checked for
safety, and `gpu/x followed` says `store-value` for a store of it (`tensor/looped_scaled.rs`,
whose loop halves an element of the register after each instruction).

### An accumulator in a loop

A product over a dimension that is longer than one tile is a loop that adds one tile per
iteration into the same register (`tensor/looped_tiles.rs`):

```rust
kernel fn tiles(q: &Buf, kt: &Buf, s: &Buf<f32>, n: u32, on: bool)
    requires grid_dim() == 1, block_dim() == 32, n <= 8,
        q.len() == 128 * 8, kt.len() == 64 * 8, s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut d = [0.0; 4];
    if on {
        for i in 0..n {
            let a = [
                q[i * 128 + g * 8 + t],
                q[i * 128 + (g + 8) * 8 + t],
                q[i * 128 + g * 8 + t + 4],
                q[i * 128 + (g + 8) * 8 + t + 4],
            ];
            let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
            d = mma_bf16(d, a, b);
        }
    }
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
}
```

What a lane supplies as C in iteration `i` is what the instruction gave it in iteration
`i - 1`, which depends on what all the lanes supplied then. The author writes no invariant.
The expansion defines the register as a function of the iteration, by recursion:

```rust
/// Element `e__` of what the register `d` of thread `tid__` holds at the head of the
/// iteration in which the loop variable is `v__` (and after the loop, with the value the
/// variable has then).
pub open spec fn mma_0_acc(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, v__: int, tid__: nat, e__: nat) -> f32
    decreases v__ - 0int, 0int
{
    if v__ <= 0int {
        Self::mma_0_init(q, kt, tid__, e__)           // what it held before the loop
    } else {
        Self::mma_0_d(q, kt, v__ - 1, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__))
    }
}
```

The functions of the instruction take the iteration: `mma_0_ab(q, kt, v__, tid__, slot__)`
is a register of A or B of a thread in iteration `v__`, `mma_0_word` is that or the bits of
`mma_0_acc`, and `mma_0_d`, `mma_0_c` and `mma_0_acc` are defined by recursion on the
iteration, of which Verus checks that it ends. The rest is as outside a loop, once per
iteration:

- `mma_inv` says, of the place of the schedule of the warp at which iteration `v__` has the
  instruction, that every lane supplies `mma_0_word(.., v__, warp * 32 + lane, slot)`.
- The loop keeps `d[e] == mma_0_acc(.., i, tid, e)` for the four elements, an invariant that
  the expansion writes. From it every lane proves its ten words in every iteration, and
  after the instruction `mma_0_kept`, which takes the iteration, gives it the next one.
- After the loop the register is `mma_0_acc` at the value that the variable has then, and
  that is what the stores and `launch` state: here
  `if on { tiles::mma_0_acc(q before, kt before, n, t, e) } else { 0.0 }`.

A register is such an accumulator when

- `r = mma_bf16(r, a, b);` is a statement of the body of the loop itself, and nothing else
  in the body assigns `r` or an element of it, or declares a local of that name;
- the loop is a `for v in lo..hi` in no other loop, with bounds that every thread of the
  block computes alike, under conditions that every thread takes alike and the inference
  knows;
- before the loop the register holds four floats that a lane can state of another lane;
- the registers of A and B are, in every iteration, values that a lane can state of another
  lane, in terms of the loop variable.

Several accumulators in one loop are each followed (`tensor/looped_two.rs`). An operand
computed from the result of an instruction of the same loop is not, and any other
instruction in a loop is checked for safety only.

The host unfolds the recursion one iteration at a time. For two tiles, lane 5 and its second
element, which is element (1, 3):

```rust
/// Element (1, 3) of the product of tile `i`, added to `c`.
pub open spec fn tile_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int, c: f32) -> f32 {
    mma_bf16_elem(1, 3, row(qm, i * 128, 1), row(km, i * 64, 3), c)
}

proof fn one_tile(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires 0 <= i,
    ensures tiles::mma_0_acc(qm, km, i + 1, 5, 1) == tile_1_3(qm, km, i, tiles::mma_0_acc(qm, km, i, 5, 1)),
{
    assert(Seq::new(16, |k: int| tiles::mma_0_a(qm, km, i, 0, 1, k)) =~= row(qm, i * 128, 1));
    assert(Seq::new(16, |k: int| tiles::mma_0_b(qm, km, i, 0, k, 3)) =~= row(km, i * 64, 3));
}

// in the host, after `tiles::launch(&mut dev, 1, 32, &q, &kt, &s, 2, true)`:
proof {
    one_tile(qm, km, 0);
    one_tile(qm, km, 1);
}
assert(r == tile_1_3(qm, km, 1, tile_1_3(qm, km, 0, 0.0f32)));
```

For a number of iterations that is not a literal the host's lemma is an induction
(`tensor/looped.rs`). A host that claims one round less than the loop has is rejected
(`tensor/looped_one_round_less.rs`).

### A register staged in shared memory

```rust
let sq = shared_buf(32);
let m = 31 - thread_idx();
sq[thread_idx()] = q[(m / 4) * 8 + m % 4];
sync_threads();
let g = thread_idx() / 4;
let t = thread_idx() % 4;
let a = [sq[31 - thread_idx()], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
```

What lane `L` finds in `sq[31 - L]` after the barrier is not something another lane could
state from the launch alone. The inference follows the cell back: it has its value from the
one store to `sq` of the block phase before, whose index is `thread_idx()`, so from thread
`31 - L`, and that thread stored a cell of `q`. The word is stated as that cell of `q`, and
`sq` does not occur in the functions of the instruction: for the host the kernel is
`tensor/tile.rs` (`tensor/staged.rs`).

The body shows it of the lane's own word before the instruction: the phase of the store is
over, so the cell is what the kernel promised of that phase if one thread stored to it (the
model's `left_phase`); the thread `31 - L` is a thread of the block and executes the store;
and no other thread may store to the cell (the race lemma of the store). If only half of the
block stores, the second of these fails, and the kernel is rejected at the instruction with
a message that says so (`tensor/staged_by_half.rs`).

A cell is followed back when the buffer has one store in the block phase before the one of
the load, that store is outside every loop and not an asynchronous copy, its index is
`e + thread_idx()` with `e` the same for the block, its value is one the inference knows,
and the phases are constants. What that thread stored may again be such a cell. The array
may be a buffer argument instead of a shared one, which no case of the suite has.

### A lie of the generator

A lie of the generator about these is rejected by the model, not by a generated lemma
(`gpu/tools/tamper.py`, experiments whose names begin with `mma-`): registers 1 and 2 of
A exchanged in `mma_0_word` and in everything derived from it (`operand-inv`); a schedule of
the warp that has a barrier where the body has the instruction (`participation`); the
register of an accumulator declared to hold, after an iteration, the lane's elements of the
result in the reverse order (`operand-inv`); a loop of four rounds followed as one of five
(`values`); and a staged register declared as what the lane itself stored, not the thread
of the cell (`operand-inv`).

### Floats of 16 bits in a body

The result of a multiply-accumulate is `f32`; the multiplicand of the next one is BF16, and
so is the output of a kernel that writes 16-bit floats. Two products with a conversion in
between are the skeleton of attention on the tensor cores (`tensor/two_products.rs`):

```rust
kernel fn attend(q: &Buf, kt: &Buf, vt: &Buf, o: &Buf)
    requires grid_dim() == 1, block_dim() == 32,
        q.len() == 128, kt.len() == 128, vt.len() == 64, o.len() == 64,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    // the scores of 16 queries against keys 0 to 7, and against keys 8 to 15
    let k0 = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let k1 = [kt[(g + 8) * 8 + t], kt[(g + 8) * 8 + t + 4]];
    let s0 = mma_bf16([0.0; 4], a, k0);
    let s1 = mma_bf16([0.0; 4], a, k1);
    // the weights of the lane's two queries: its fragment of a 16 x 16 matrix of BF16
    let p = [
        f_to_bf16(s0[0].exp2()) | (f_to_bf16(s0[1].exp2()) << 16),
        f_to_bf16(s0[2].exp2()) | (f_to_bf16(s0[3].exp2()) << 16),
        f_to_bf16(s1[0].exp2()) | (f_to_bf16(s1[1].exp2()) << 16),
        f_to_bf16(s1[2].exp2()) | (f_to_bf16(s1[3].exp2()) << 16),
    ];
    let v = [vt[g * 8 + t], vt[g * 8 + t + 4]];
    let d = mma_bf16([0.0; 4], p, v);    // the weights times the values
    o[g * 4 + t] = f_to_bf16(d[0]) | (f_to_bf16(d[1]) << 16);
    o[(g + 8) * 4 + t] = f_to_bf16(d[2]) | (f_to_bf16(d[3]) << 16);
}
```

Nothing is loaded between the products. What a lane supplies to the third instruction, two
weights to a word, is a function of what the lanes loaded at the start, so every lane can
state it of every other lane, and the host learns an element of the output in terms of what
it uploaded:

```rust
/// The score of query `r` against key `k`: keys 0 to 7 are the first 64 cells of `km`.
pub open spec fn score(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, r: int, k: int) -> f32 {
    mma_bf16_elem(r, k % 8, row(qm, 0, r), row(km, (k / 8) * 64, k % 8), 0.0f32)
}

/// The weights of query `r`: sixteen BF16 elements.
pub open spec fn weights(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| bf16_of_f32(fexp2(score(qm, km, r, k))))
}

// in the host, after `attend::launch(&mut dev, 1, 32, &q, &kt, &vt, &o)`:
let w = dev.download(&o, 9 * 4 + 1);    // elements (9, 2) and (9, 3) of the output
assert(half(w, 1) == bf16_of_f32(mma_bf16_elem(9, 3, weights(qm, km, 9), row(vm, 0, 3), 0.0f32)));
```

The upper half of the cell is the BF16 pattern of row 9 of the weights times column 3 of the
values; a weight is the pattern of `exp2` of a score, and a score is a row of `q` times a
key. The host's lemma is three steps (the two rows of the scores, the row of the weights,
the column of the values), and it uses the model's lemmas about `half` and `pack16`. The
weights of this case are not normalised. The same kernel with each pair of weights packed
the other way round is as safe and computes another product; `launch` says so, and the
host's claim is refused (`tensor/two_products_swapped.rs`).

What the author writes:

- **The conversions**, by the names of the model: `f_to_bf16(x)`, a `u32` below 2^16, and
  `bf16_to_f(h)`. The inference names their results (`bf16_of_f32`, `f32_of_bf16`) and
  computes nothing, as the model has no law between them (`bf16/no_round_trip.rs`).
- **Two elements in a word**, with Rust's own operators: `lo | (hi << 16)`, in either order.
  Where `lo` is a value that the inference knows to be below 2^16 (the result of
  `f_to_bf16`, a half of a word, a value masked to 16 bits or fewer, a literal), the word is
  the model's `pack16(lo, hi)`, and `launch` states the cell so (`bf16/packed_output.rs`;
  the host that claims the other half is `bf16/other_half.rs`). `hi` may be any word:
  `pack16` keeps its lower half.
- **A half of a word**, likewise: `w & 0xffff` or `w % 65536`, and `w >> 16` or `w / 65536`.
  As the pattern that `bf16_to_f` takes it is stated as the model's `half(w, 0)` and
  `half(w, 1)`, also when a condition chooses the half (`bf16/input.rs`). The pattern has
  to have 16 bits: a whole cell is refused at the call (`bf16-pattern`,
  `bf16/whole_word.rs`).

To the inference a mask is a remainder and a shift right is a quotient, and Verus does not
know that of Rust's operators by itself. The body shows it at each operation, by Verus's
bit-vector solver: of `x & m` for a mask `2^k - 1`, of `x >> k`, and of `lo | (hi << 16)`
that it is `pack16(lo, hi)` when `lo` is below 2^16; a call of `bf16_to_f` comes with what
the two halves of a word are. Two things about these proofs were wrong before this stage and
are not specific to BF16:

- A shift right had none. A kernel that stores `x[i] >> 3` was followed and then refused by
  Verus at the promise of its thread. No case had a shift; `values/split_word.rs` is one
  now.
- A proof was written only where the pass that writes the body knew the operands. That pass
  knows less than the pass that follows the values: not what a multiply-accumulate returns,
  and not what a local holds after a loop. The pass for values now records where it
  recognised such an operation, and the body gets the proof there too. Without it the
  kernel above was refused at its third instruction.

A lie of the generator is rejected by the model (`gpu/tools/tamper.py`): a stored word
declared with its two elements exchanged (`values`), the converted half declared as the
other one (`values`), and the pairs of weights that the lanes hand to the second product
declared the other way round (`operand-inv`).

### Several stores of one thread to one buffer

A lane stores four elements. The values are followed when the stores of a thread to a buffer
in one block phase are outside every loop and their indices differ by a constant that is not
zero (`values/two_cells.rs`). `NAME::BUF_cell(b, t)` asks `launch` about all the cells that
thread `t` of block `b` stores to in `BUF`, and a cell that no thread stores to holds what it
held; in the expansion there is a lemma for each store (`BUF_holds_SITE`). A kernel outside
the rule has the reason `several-stores`. The rule decides which kernels are followed, not
what is trusted: an expansion that follows two stores to one cell as stores to two is
rejected by the model, at the promise of the thread (`values`; the experiment
`two-stores-one-cell`). A load, in a later phase, from a shared array that a thread stored
to several times in one phase is not followed yet (`load-origin`).

### What the host has to do

`launch` states the element as `tile::mma_0_d(..)`, in terms of what the lanes supply. The
host wants rows. The two are equal, and Verus shows it when asked for the two sequences
(the two lines of `element_9_3` above). The place matters: asked in the host after the
launch, where every clause of the postcondition is in sight, the two equalities are
expensive, and for `tensor/elements.rs` Verus's default resource limit was not enough. In a
lemma of their own every case passes with less than half of it. An author who wants to spare
every host the lemma states the matrix view once, in an `ensures` of the kernel with its
proof (RFC 0007, kind B).

## What the accepted text did not settle for stage 3

The accepted text names the stage (the conversions in a body, 16-bit output) and the
model's functions. The rest is as built, and is the maintainer's to confirm:

1. **Operators, not names, for the pair and the halves.** A kernel writes
   `lo | (hi << 16)`, `w & 0xffff` and `w >> 16`, and the kernel says `pack16` and `half`.
   The alternative is `pack16(lo, hi)` and `half(w, e)` as operations of the kernel syntax,
   which the model would have to get as executable functions. The operators need nothing in
   the model and are what CUDA code has; the price is point 2.
2. **The pair is recognised by its shape.** `|` of an operand and an operand shifted left by
   the literal 16, with a lower operand that the inference knows to be below 2^16. Written
   with `+`, as a multiplication by 65536, or with a lower operand of which nothing is
   known, the word is a value that the inference does not know: the kernel is checked for
   safety, and `gpu/x followed` says `store-value`. (With `+` Verus also asks, as for any
   sum in Rust, that it does not overflow.)
3. **The twin.** A kernel with a conversion and no multiply-accumulate has a twin, which
   declares the two conversions as device functions without a body. The reference accepts
   such a twin, and it agrees on the five cases of `bf16/`.

## Not built

2. Of stage 2: an instruction in a loop that is not an accumulator as above (its result
   stored or put into another register in the iteration, a register that the loop changes
   in another way as well, a loop in a loop, a `while`), and a staged register that is not
   from one store `e + thread_idx()` of the phase before. The second is the shape of a
   kernel that fetches its tiles into shared memory in a loop, and belongs with the fetch
   of a tile (RFC 0010, stage 3). Such kernels are checked for safety.
3. Of stage 3: a pair or a half that is not written as above (point 2 of the section
   before).

One cost that showed: a kernel of two warps with the four stores of every lane
(`w = thread_idx() / 32`, `g = thread_idx() % 32 / 4`, `t = thread_idx() % 4`) has ten race
lemmas for `s`, and one of them took more than half of Verus's default resource limit.
`tensor/two_warps.rs` therefore stores two of the four elements. The proofs of races between
indices with several divisions and remainders may need hints before a kernel of that shape
is practical.

## The conversions between `f32` and BF16 (in the trusted model)

The result of one multiply-accumulate is `f32`. An attention kernel feeds it, after the
softmax, into the next one as a 16-bit multiplicand, and writes its output as 16 bits. Both
need the device's conversion:

```rust
/// `cvt.rn.bf16.f32` (CUDA's `__float2bfloat16`): the BF16 value nearest to a float, as its pattern.
pub uninterp spec fn bf16_of_f32(x: f32) -> u32;
/// `cvt.f32.bf16` (CUDA's `__bfloat162float`): the float that a BF16 pattern stands for.
pub uninterp spec fn f32_of_bf16(h: u32) -> f32;

pub fn f_to_bf16(x: f32) -> (r: u32)  ensures r == bf16_of_f32(x), r <= 0xffff
pub fn bf16_to_f(h: u32) -> (r: f32)  requires h <= 0xffff  ensures r == f32_of_bf16(h)
pub proof fn lemma_bf16_is_16_bits(x: f32)  ensures bf16_of_f32(x) <= 0xffff
```

What is trusted: that each conversion is a function of its operand, as for every float
operation of the model, and that the result of the conversion to BF16 has 16 bits. No law
relates the two conversions: a float is not said to survive the way to 16 bits and back
(`BN1`; it does not, for most floats), and no pattern is computed (`BN2`). The conversion
from BF16 takes one half of a register, which is an obligation (`bf16-pattern`, `BN3`).
`pack16(lo, hi)`, the word with two 16-bit elements, and the two lemmas about `half` are
proved, not assumed. `BV1` probes the contracts: they are not contradictory, and they do not
show that the conversion is injective or a truncation. With them, a kernel written against
the model that writes two converted floats into one cell tells the host which float went
into which half (`BP1`), and one that reads a buffer of BF16 values as floats tells it which
half it read (`BP2`).

A law that could be added later, and is not in the model: the conversion from BF16 is exact,
`f32_of_bf16(h) == f32_of_bits(h << 16)`. CUDA 13's `cuda_bf16.hpp` implements
`__bfloat162float` that way on devices before sm_90 (the pattern moved into the upper half of
a register) and with `cvt.f32.bf16` from sm_90 on. No kernel in sight needs it.

## Not in this RFC

- `ldmatrix` and `stmatrix`. A kernel written in this syntax loads its registers with plain
  loads at the indices of the layout, as above. `ldmatrix` does the same in one instruction,
  through a row address that another lane supplies: a collective with a footprint, which is
  a rule of the model and gets its own RFC.
- The half-precision form (`...f32.f16.f16.f32`, `cvt.rn.f16.f32`). It has the same layout;
  in the model it would be one more primitive and one more pair of conversions.
- Other shapes (`m16n8k8`, the 8-bit forms), and an instruction that leaves registers of the
  result out (the row sum by a multiplication with ones).
- What a result is as a number (RFC 0008).

## The reference

faial-subgroup has the multiply-accumulate as a collective under the names of CUDA's `wmma`
interface (`mma_sync`, with `load_matrix_sync` and `store_matrix_sync`), and requires its
operands to be `nvcuda::wmma::fragment`s. A kernel of this RFC fills its registers itself,
for which the reference has no form. So a kernel with `mma_bf16` has no twin: the printer of
twins says so, and the conformance tool records the case as one without a twin, as for the
asynchronous copies (RFC 0010). The cases without the instruction have twins, and the
reference agrees: the two of several stores (`values/two_cells.rs` and its rejected
variant), `values/split_word.rs`, and the five of `bf16/`.
