# RFC 0012: the tensor-core multiply-accumulate in the kernel syntax

Status: accepted by the maintainer (2026-12-10), with all six choices as proposed: a register
is a fixed-size array, the instruction is `mma_bf16(c, a, b)`, `launch` states an element of
a result as `NAME::mma_K_d(..)`, several stores of one thread to one buffer are followed
when the cells differ, the conversions between `f32` and BF16 enter the trusted model as
proposed and without a law, and BF16 is the only 16-bit format. Stage 1 is in the expansion
(`source/gpu_kernel`); the cases are `gpu/tests/kernels/tensor` and
`gpu/tests/kernels/values/two_cells.rs`, and the target that was written by hand is an item
of the model with its two rejected variants (`TS1`, `TSN1`, `TSN2`). The conversions are in
the model (`gpu/lib/gpu.rs`, `gpu/ASSUMPTIONS.md`), with their items in
`gpu/tests/model/bf16`. This file keeps what is not built, and four points where the build
differs from the accepted text, which are the maintainer's to confirm.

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
  `acc[1] = x`, `acc[1] += x` for floats), and what a branch leaves in it.
- **The instruction** is `mma_bf16(c, a, b)`, the model's name and its order of operands, and
  its result is the lane's fragment of `C + A * B`.
- **The contract** has to give complete warps (here `block_dim() == 32`): the model allows
  the instruction in a warp of 32 threads only (`tensor/short_warp.rs`).

Like a shuffle, the instruction is one event of the schedule of the warp (`WarpEv::Mma`), and
is refused under a condition that the lanes of a warp may take differently, and after a lane
may have left (`tensor/lane_guarded.rs`, `tensor/exit_before.rs`).

### What is checked, and what the host learns

Every kernel with the instruction is checked for safety: every lane of a complete warp
executes it at the same place of the schedule, and no access races. That holds in a loop
too (`tensor/looped.rs`), and whatever the registers hold.

The host learns an element of a result where the instruction says what every lane supplies.
It does when it is outside every loop, under conditions that every thread takes alike and
the inference knows, and each of its ten words is a value that a lane can state of another
lane:

- a load from a buffer that no thread stores to, at an index of the lane,
- a parameter, a literal, and an operation on such values (`tensor/elements.rs`),
- an element of the result of an earlier instruction that says what every lane supplies,
  and a float computed from one (`tensor/chained.rs`).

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
   `mma_inv`. If the generator had the layout wrong, this lemma would fail.
3. **The values of the stores.** Element `e` of the result of the thread is `mma_K_d` at
   the row and the column that PTX gives the lane (`mma_row`, `mma_col` of the model). The
   promise of the phase and the postcondition of `launch` follow as for any stored float.

Otherwise the result is a value that the inference does not know: the kernel is checked for
safety, and `gpu/x followed` says `store-value` for a store of it (`tensor/in_place.rs`,
where C is loaded from the buffer that the result is stored to, and `tensor/looped.rs`).

A lie of the generator about these is rejected by the model, not by a generated lemma
(`gpu/tools/tamper.py`, the experiments whose names begin with `mma-`): registers 1 and 2 of
A exchanged in `mma_0_word` and in everything derived from it (`operand-inv`), and a schedule
of the warp that has a barrier where the body has the instruction (`participation`).

### Several stores of one thread to one buffer

A lane stores four elements. The values are followed when the stores of a thread to a buffer
in one block phase are outside every loop and their indices differ by a constant that is not
zero (`values/two_cells.rs`). `NAME::BUF_cell(b, t)` asks `launch` about all the cells that
thread `t` of block `b` stores to in `BUF`, and a cell that no thread stores to holds what it
held. The rule decides which kernels are followed, not what is trusted: an expansion that
follows two stores to one cell as stores to two is rejected by the model, at the promise of
the thread (`values`; the experiment `two-stores-one-cell`). A load, in a later phase, from a shared array that a thread stored to several times in
one phase is not followed yet (`load-origin`).

### What the host has to do

`launch` states the element as `tile::mma_0_d(..)`, in terms of what the lanes supply. The
host wants rows. The two are equal, and Verus shows it when asked for the two sequences
(the two lines of `element_9_3` above). The place matters: asked in the host after the
launch, where every clause of the postcondition is in sight, the two equalities are
expensive, and for `tensor/elements.rs` Verus's default resource limit was not enough. In a
lemma of their own every case passes with less than half of it. An author who wants to spare
every host the lemma states the matrix view once, in an `ensures` of the kernel with its
proof (RFC 0007, kind B).

## Where the build differs from the accepted text

1. **Which stores are followed.** Accepted: several stores of a thread to one buffer are
   followed "when Verus shows the cells to differ". Built: the inference decides when to
   try, by the rule above (one block phase, outside loops, indices a nonzero constant
   apart), and a kernel outside it has the reason `several-stores` as before. Verus still
   checks the promise of every store. One case of the suite is followed that was not:
   `faial/racy_mutation.rs`, which is rejected for its race as before.
2. **A register is not refused by a name.** The text gave three forms (an array literal, a
   literal index, an assigned element). The inference follows the forms listed above; an
   array used in another way (an index that is not a literal, a method) is accepted as
   before this RFC, and its elements are then values that are not known. No capability was
   added to `gpu/x capabilities`. `[e; N]` is written out by the expansion as an array
   literal of N copies, because the model allows a kernel the operations of the device
   only, and Rust's repeat expression is a function of `vstd` for Verus.
3. **The names in the expansion.** The parameters that the expansion owns end in `__`
   (`tid__`, `slot__`, `warp__`, `r__`, `j__`), so that a parameter of the kernel named
   `tid`, `warp`, `r` or `j` is not taken for one of them. With several stores to a buffer there is a lemma for each
   (`BUF_holds_SITE`), where `TS1` has one; the name for the host is one, as accepted. The
   layout in `mma_K_a` and `mma_K_b` is written with the register computed directly, not as
   the model's `i / 2` and `i % 2` of an element number: that is cheaper in a host's proof,
   and `mma_K_kept` shows it to be the model's.
4. **More than stage 1.** The result of an instruction as an operand of a later one, a float
   computed from a result, and the instruction under a condition that every thread takes
   alike (`tensor/flagged.rs`) were listed for stage 2 or not at all. Outside loops they
   came with the mechanism and are built.

## Not built

2. Operands that a lane cannot state of another lane from the launch alone: a cell of shared
   memory that another thread stored in an earlier phase, a cell of the buffer that the
   kernel stores to, and the result of an earlier multiply-accumulate in a loop (an
   accumulator over the chunks of a head dimension, `acc = mma_bf16(acc, a, b)`, with an
   invariant on the register as in RFC 0007, kind C).
3. The conversions in a body (`f_to_bf16`, `bf16_to_f` are in the model and not in the
   kernel syntax), and 16-bit output.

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
asynchronous copies (RFC 0010). The two cases of several stores without the instruction
(`values/two_cells.rs` and its rejected variant) have twins, and the reference agrees.
