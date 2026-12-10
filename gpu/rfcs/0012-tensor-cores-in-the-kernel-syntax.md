# RFC 0012: the tensor-core multiply-accumulate in the kernel syntax

Status: accepted by the maintainer (2026-12-10), with all six choices at the end as proposed.
It has two parts. The first changes nothing in the trusted model, and nothing of it is in
the expansion (`source/gpu_kernel`) yet: a target written by hand and two rejected variants
are items of the model (`TS1`, `TSN1`, `TSN2` in `gpu/tests/model/tensor_syntax`). The
second is one addition to the trusted model, the conversions between `f32` and BF16. It is
in the model (`gpu/lib/gpu.rs`, `gpu/ASSUMPTIONS.md`) as it was proposed, and its six items
are items of the model (`gpu/tests/model/bf16`).

## The question

Since RFC 0008 the model has the multiply-accumulate of the tensor cores
(`Thread::mma_bf16`, the instruction `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
with its value: element (r, j) of the result is one function, `mma_bf16_elem`, of row r of A,
column j of B and C[r][j]. A kernel written by hand against the model uses it (`TP2` of
`gpu/tests/model/tensor_values`), and spells out what no author should have to: which word
every lane supplies in which register (`mma_inv`), the proof that the matrices of the
instruction are therefore the uploaded ones, and the promise for every cell.

The kernel syntax cannot call the instruction at all. It has no register of several words,
and the inference has no event for it. The attention kernel this port aims at first does
its two matrix products with it. This RFC is about what its author writes, and what the host
then knows.

## The example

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
of the result in terms of what it uploaded:

```rust
tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
assert(tile::s_cell(0, 5));                 // lane 5 holds element (9, 3)
let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
assert(r == mma_bf16_elem(
    9,
    3,
    Seq::new(16, |k: int| half(before.mem(q.id(), 9 * 8 + k / 2), (k % 2) as nat)),   // row 9 of q
    Seq::new(16, |k: int| half(before.mem(kt.id(), 3 * 8 + k / 2), (k % 2) as nat)),  // row 3 of kt
    3.0f32,                                                                           // c[9 * 8 + 3]
));
```

As for every float operation (RFC 0008), the host learns which function of which values, not
a number: PTX leaves the order of the sixteen additions and their rounding open.

`TS1` is this kernel as the expansion is to write it, with this host, and Verus accepts it
against the model as it is today.

## What the author writes

- **A register of several words** is a fixed-size array of `u32` or `f32`: `[u32; 4]` for a
  lane's fragment of A, `[u32; 2]` for B, `[f32; 4]` for C and for the result. It is written
  as an array literal, its elements are read as `d[0]` with a literal index, and an element
  may be assigned (`acc[1] = ..`). An array is a local of the thread like a `u32`: it is not
  a buffer, has no footprint and cannot race.
- **The instruction** is `mma_bf16(c, a, b)`, the model's name and its order of operands, and
  its result is the lane's fragment of `C + A * B`.
- **The contract** has to give complete warps (`block_dim() % 32 == 0`, here
  `block_dim() == 32`): the model allows the instruction in a warp of 32 threads only.

Like a shuffle, the instruction is refused under a condition or in a loop that not every
lane of the warp takes alike, and after a lane may have left. Those rules are the model's
and are in the expansion for shuffles today; the instruction is one more event of the warp
schedule (`WarpEv::Mma`).

## What the expansion writes

`TS1` has every line. Up to the event it is what the generator prints today for the same
kernel with a shuffle where the multiply-accumulate is. What is new:

1. **What every lane supplies.** For each of the ten registers the inference has a value, as
   for anything a thread stores: here ten loads from buffers that no thread stores to. They
   become one function of the kernel, of the thread and the register,

   ```rust
   pub open spec fn mma_0_word(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32,
                               c: spec_fn(int) -> u32, tid: nat, slot: nat) -> u32
   ```

   with the buffers as functions of the cell, so that the same text serves in the kernel
   (the cells as every thread of the launch loads them) and in `launch` (the cells of the
   device before). The kernel's `mma_inv` says that lane `lane` of warp `warp` supplies
   `mma_0_word(.., warp * 32 + lane, slot)`. Every lane proves that of its own ten words
   before the instruction and is given it of the other lanes afterwards: that is the rule
   of the model, and nothing about it is new.
2. **What the device computes from it.** `mma_0_d(.., warp, r, j)` is `mma_bf16_elem` of
   row r of A, column j of B and C[r][j], each element read from the lane and the register
   that hold it. The arithmetic of the layout is the model's (`mma_a`, `mma_b`, `mma_c`),
   with `mma_0_word` where the model has the operand of the run. One lemma per instruction
   (`mma_0_kept`) shows that the model's `mma_d` is `mma_0_d` once every lane kept
   `mma_inv`. If the generator had the layout wrong, this lemma would fail.
3. **The values of the stores.** Element `e` of the result of the thread is `mma_0_d` at
   the row and the column that PTX gives the lane (`mma_row`, `mma_col` of the model). The
   promise of the phase and the postcondition of `launch` follow as for any stored float.
4. **Several stores of one thread to one buffer.** Today the inference follows values only
   if a thread stores to a buffer once in a block phase (`several-stores` in
   `gpu/x followed`). A lane stores four elements. The promise of the phase is already a
   conjunction over the stores of a thread; with several, a thread that stores twice to one
   cell cannot keep it, and Verus says so at the end of the phase. So the restriction is
   lifted for stores to cells that Verus shows to differ, and `NAME::BUF_cell(b, t)` asks
   `launch` about all the cells that thread `t` of block `b` stores to in `BUF`.

`TSN1` is the same expansion with registers 1 and 2 of A exchanged in `mma_0_word`, and
everything derived from it changed consistently: the lane cannot show that its words are
what the kernel says, and the model rejects it. `TSN2` is a host that claims another row.

### What the host has to do

`launch` states the element as `tile::mma_0_d(..)`, in terms of what the lanes supply. The
host above wants rows. The two are equal, and Verus shows it when asked for the two
sequences:

```rust
assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 0, 9, k))
    =~= Seq::new(16, |k: int| half(before.mem(q.id(), 9 * 8 + k / 2), (k % 2) as nat)));
```

(and the same for B). An author who wants to spare every host these two lines states the
matrix view once, in an `ensures` of the kernel with its proof (RFC 0007, kind B).

## Stages

1. Registers, the instruction outside loops, operands that are loads from buffers no thread
   stores to (or parameters and literals), several stores of one thread to one buffer. The
   kernel above, cases in `gpu/tests/kernels`, tamper experiments.
2. Operands the inference has to state for another lane from more than the launch: a cell
   of shared memory that another thread stored in an earlier phase, the result of an earlier
   multiply-accumulate (an accumulator over the chunks of a head dimension, `acc =
   mma_bf16(acc, a, b)` in a loop, with an invariant on the register as in RFC 0007, kind
   C), a float computed from a result.
3. After the second part of this RFC is decided: the conversions in a body, and 16-bit
   output.

## The second part: conversions between `f32` and BF16 (a change to the trusted model)

The result of one multiply-accumulate is `f32`. An attention kernel feeds it, after the
softmax, into the next one as a 16-bit multiplicand, and writes its output as 16 bits. Both
need the device's conversion. The block that was proposed, and is in the model now:

```rust
/// `cvt.rn.bf16.f32` (CUDA's `__float2bfloat16`): the BF16 value nearest to a float, as its pattern.
pub uninterp spec fn bf16_of_f32(x: f32) -> u32;
/// `cvt.f32.bf16` (CUDA's `__bfloat162float`): the float that a BF16 pattern stands for.
pub uninterp spec fn f32_of_bf16(h: u32) -> f32;

pub fn f_to_bf16(x: f32) -> (r: u32)  ensures r == bf16_of_f32(x), r <= 0xffff
pub fn bf16_to_f(h: u32) -> (r: f32)  requires h <= 0xffff  ensures r == f32_of_bf16(h)
pub proof fn lemma_bf16_is_16_bits(x: f32)  ensures bf16_of_f32(x) <= 0xffff
```

What is trusted:

- that each conversion is a function of its operand, as for every float operation of the
  model;
- that the result of the conversion to BF16 has 16 bits.

Nothing else. No law relates the two conversions: a float is not said to survive the way to
16 bits and back (`BN1`; it does not, for most floats), and no pattern is computed (`BN2`).
The conversion from BF16 takes one half of a register, which is an obligation
(`bf16-pattern`, `BN3`). `pack16(lo, hi)`, the word with two 16-bit elements, and the two
lemmas about `half` are proved, not assumed. `BV1` probes the new contracts: they are not
contradictory, and they do not show that the conversion is injective or a truncation.

With it, a kernel that writes two converted floats into one cell tells the host which float
went into which half (`BP1`), and a kernel that reads a buffer of BF16 values as floats
tells it which half it read (`BP2`).

A law that could be added later, and is not proposed now: the conversion from BF16 is exact,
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
interface (`mma_sync` on fragments, with `load_matrix_sync` and `store_matrix_sync`). A
kernel of this RFC fills its registers itself. How its twin is to be
printed, and whether the reference reads it, is to be found out in stage 1; until then such
a case has no twin.

## What the maintainer decided

Every choice as proposed (2026-12-10).

1. **How a register is written.** Proposed: a fixed-size array, an array literal, a literal
   index. The alternative, four scalars and a call with ten arguments, needs nothing new in
   the syntax and reads badly.
2. **How the instruction is written.** Proposed: `mma_bf16(c, a, b)`, the model's name and
   order. The alternative is PTX's order, `(a, b, c)`, under another name.
3. **What `launch` says about a result.** Proposed: the element as `NAME::mma_K_d(..)`, in
   terms of what the lanes supply, which the host or an `ensures` of the kernel turns into
   rows and columns. The alternative, rows and columns printed by the generator, needs the
   inference to simplify the layout's divisions and remainders; it can come later without
   changing what a host may conclude.
4. **Several stores of one thread to one buffer.** Proposed: followed when Verus shows the
   cells to differ, and one name `NAME::BUF_cell(b, t)` for all of them.
5. **The conversions.** Proposed: accept the block as it is,
   without a law. The alternatives: with the law above, or not before a kernel needs them.
6. **Which 16-bit format.** Proposed: BF16 only, which is what the model has. Half precision
   would be a further addition of the same shape, proposed when it is wanted.
