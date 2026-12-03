# RFC 0008: floats and tensor cores, with values

Status: proposal, with a prototype (`gpu/proto/tensor_values/`). It builds on RFC 0005 and
RFC 0006. Nothing of it is in the model (`gpu/lib/gpu.rs`). It is for the maintainer's
review: it adds to the trusted model.

## What is missing

The model says what a cell holds (RFC 0005, RFC 0006), and a cell holds a `u32`. The kernel
this work aims at computes with floats, most of it on the tensor cores. Today the model has
the tensor-core instruction for safety only: `mma_bf16` checks that a complete warp executes
it together, and says nothing about its result. A float can be kept in a cell as its bits,
and nothing is said about an operation on floats.

What "correct" means was decided with RFC 0005, in two layers. This RFC is the first layer:
the kernel's output is the output of a specification program, the same operations in the
same order, over operations that are not interpreted. That a sum of products is a sum of
products, over the reals, is the second layer and not here.

## An example

```c
__global__ void saxpy(float a, const float *x, float *y) {       // one block
  y[threadIdx.x] = a * x[threadIdx.x] + y[threadIdx.x];
}
```

After the launch the host knows that `y[i]` holds the bits of

    fadd(fmul(a, x[i]), y[i])            for the x and the y it uploaded,

where `fmul` and `fadd` are names for what the device's `mul.f32` and `add.f32` do. It does
not know which number that is: with a = 2, x[1] = 2 and y[1] = 4 it cannot conclude that
`y[1]` holds 8 (`tn1`). What it has is the specification program, to which a later proof
about real numbers can be attached.

## Floats

- **A cell holds 32 bits, and a float is kept as its bits** (`float_as_uint`,
  `uint_as_float`, which the model has). New: the two conversions are inverse to each other
  (`f32_of_bits`, two lemmas), so a float that one thread stores and another loads is the
  same float (`tp3_accumulate.rs`).
- **An operation of the device on floats is a function of its operands.** `f_add`, `f_sub`,
  `f_mul`, `f_div`, `f_max`, `f_exp2`, `f_log2`, `f_lt` return the value of an uninterpreted
  function (`fadd`, ...). A kernel that uses Rust's `+` on floats instead gets what Verus
  says about it, which is less: a relation, not a function.
- **A 16-bit element is kept in the lower half of a cell.** The multiplicands of the
  tensor-core instruction are 16-bit floats, two to a register. A kernel packs two cells
  into a register itself (`pack` in `tp2_mma_tile.rs`). This is one more thing in which a
  first version of the kernel differs from the real one, to be said in its header: 32 bits
  of memory per 16-bit element.

## The tensor-core multiply-accumulate

`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` computes D = A * B + C for a 16 x 16
matrix A and a 16 x 8 matrix B of 16-bit floats and 16 x 8 matrices C and D of `f32`. The
matrices are those of the warp: every lane holds a fragment of each in registers, and gets
back its fragment of D. PTX gives the layout ("Matrix Fragments for mma.m16n8k16 with
floating point type"), with groupID = lane >> 2 and threadID_in_group = lane % 4:

| Matrix | Fragment of a lane | Row | Column |
|---|---|---|---|
| A | a0 .. a7, in four registers, two elements each, low to high | groupID for a0, a1, a4, a5; groupID + 8 otherwise | threadID_in_group * 2 + (i & 1), + 8 for a4 .. a7 |
| B | b0 .. b3, in two registers | threadID_in_group * 2 + (i & 1), + 8 for b2, b3 | groupID |
| C, D | c0 .. c3, in four registers | groupID for c0, c1; groupID + 8 for c2, c3 | threadID_in_group * 2 + (i & 1) |

and says of the result: "The accumulation order, rounding, and handling of subnormal inputs
are unspecified."

**What a lane gets depends on what the other 31 lanes supply**, as with a shuffle, and the
model treats it as it treats a shuffle. `Run::mma_operand(warp, pos, lane, slot)` is the
word a lane supplies (four registers of A, two of B, the bits of four elements of C). The
kernel declares what every lane supplies (`Protocol::mma_inv`, like `operand_inv`); every
lane proves it for its own ten words before the instruction, and after it may assume it of
the words of all lanes of the warp.

**The value.** Element (r, j) of D is

    mma_bf16_elem(r, j, row r of A, column j of B, C[r][j])

where the row and the column are collected from the words of the lanes that hold them by
the layout above (`mma_a`, `mma_b`, `mma_c`), and `mma_bf16_elem` is one uninterpreted
function. It is not said to be a sum, because PTX does not say in which order it is one. It
has the position (r, j) as an argument, so that nothing is assumed about two positions being
computed alike.

`tp2_mma_tile.rs`: one warp loads A, B and C from buffers, every lane the elements the
layout gives it, executes the instruction and stores its four elements of D. The kernel's
`mma_inv` says which uploaded elements a lane has in which register. From it, by lemmas
without threads (`tile_a` to `tile_d`, 70 lines), what a lane receives is the function of
the uploaded matrices, which is the promise for its cells. The host then knows

    d[9][3] == mma_bf16_elem(9, 3, row 9 of A, column 3 of B, C[9][3])     as uploaded.

## The changes to the trusted model

`diff gpu/lib/gpu.rs gpu/proto/tensor_values/gpu_tensor.rs` is the whole of it: 268 lines
added, of which 72 are comments, and 4 removed.

1. **`Run::mma_operand`**, **`Protocol::mma_inv`**, `State::mma_ok`: the words of a
   multiply-accumulate and the kernel's invariant on them.
2. **`mma_bf16`**: a lane must prove the invariant for its ten words; afterwards it knows
   that its words are its operands, that every lane's words satisfy the invariant, and its
   four elements of D.
3. **The layout**: `mma_a`, `mma_b`, `mma_c` (for a row and a column: the lane and the place
   that hold the element), `mma_row`, `mma_col` (for a lane and a place of C and D: the row
   and the column), `half`, `mma_word`, and `mma_d`.
4. **`mma_bf16_elem`**: the uninterpreted function.
5. **Floats**: `f32_of_bits` and the two lemmas; one more clause each on `float_as_uint` and
   `uint_as_float`; the eight operations and their functions.

## What decides whether it is sound, with the items that check it

- **The layout is PTX's.** The model reads the layout from the element to the lane; PTX
  gives it from the lane to the element. `tj1_layout.rs` has PTX's text as functions and
  proves that the two readings agree and that every element of every matrix is held exactly
  once. What no proof can check is that the text was copied correctly: the table above and
  the comments in the file are to be compared with PTX.
- **A lane answers for what it supplies** (`tn2`: two elements in the wrong order are
  rejected at the instruction), **and may rely on the others only after the instruction**,
  which all lanes of the warp execute together (`tn6`).
- **The result is the element of its own position**: stored to another cell it is not what
  the kernel promised (`tn3`), and the host cannot take it for the product with another row
  (`tn4`).
- **Nothing is computed** (`tn1`), **and nothing false follows** where every fact about the
  instruction is in scope (`tn5`).

## What stays an assumption

- **Each of these instructions of the device is a function of the bits of its operands**:
  the same operands give the same result, in every warp, block and launch. Where PTX calls a
  result unspecified (the accumulation order and rounding of the multiply-accumulate, the
  approximations `ex2.approx` and `lg2.approx`, the bits of a NaN) this is all that is
  assumed about it. One device is meant: the functions do not have the device as an
  argument.
- **An element of D depends on its row of A, its column of B and its element of C**, and on
  nothing else of the three matrices.
- **A float is its 32 bits.**
- For a backend: a float operation of the kernel becomes the instruction it is named after,
  without reassociation or contraction.

## Not in this proposal

- The other forms of the instruction (`.f16` multiplicands: the same layout and another
  function; other shapes), `ldmatrix`, `stmatrix`.
- Conversions between 16-bit and 32-bit floats (`cvt`): the kernel that needs them will say
  which.
- What the functions are as numbers: the second layer.
- Floats and the multiply-accumulate in the kernel syntax.

## State

2026-12-02: `gpu/proto/tensor_values/run.sh`, 10 items, 0 mismatches. What the proposal
costs existing code: nothing. The 168 items of the model suite, checked against the copy
instead of the model, all come out as before (the kernels that use `mma_bf16` for safety
only declare no invariant on its operands, and have nothing new to prove).

| Item | Shows |
|---|---|
| `tp1_float_saxpy.rs` | the example |
| `tp2_mma_tile.rs` | one multiply-accumulate of a warp, with its value; the host knows an element of D in terms of the matrices it uploaded |
| `tp3_accumulate.rs` | a float stored by one thread and loaded by another is the same float; two operations in a row |
| `tn1` to `tn6` | the six rejections named above and in their headers |
| `tj1_layout.rs` | the proof about the layout |
