# RFC 0011: typed cells and float values in the kernel syntax

Status: proposed (2026-12-10). Nothing of it is in the expansion (`source/gpu_kernel`), and
it changes nothing in the trusted model. Two targets written by hand and two rejected
variants are items of the model (`FT1`, `FT2`, `FN1`, `FN2` in
`gpu/tests/model/typed_cells`). Five choices at the end are the maintainer's.

## The question

Since RFC 0008 the model can say what a kernel computes with floats: a cell holds 32 bits, a
float is kept in a cell as its bits, and every operation of the device on floats is a named
function of its operands (`fadd`, `fmul`, `fmax`, ..). A kernel written by hand against the
model uses that (`TP1` of `gpu/tests/model/tensor_values`).

In the kernel syntax the cells of a buffer are `u32` (`typed-buffers` in
`gpu/x capabilities`). An author can already call the model's functions on the bits,

```rust
y[thread_idx()] = float_as_uint(f_add(uint_as_float(y[thread_idx()]), a));
```

and such a kernel is checked for races, bounds and barriers like any other. But the
inference has no rule for these calls, so the launch says nothing about what the kernel left
(`gpu/x followed` reports `not-followed store-value`). An attention kernel computes with
floats almost everywhere. This RFC is about what its author writes, and what the host then
knows.

## The example

The running row maximum of an attention kernel, reduced to its shape: every tile of the
input is scaled and staged in shared memory, and each thread folds one column into a maximum
that it keeps in a register across the barriers.

```rust
pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

/// The maximum of column `c` over the first `t` tiles of 64, from minus infinity.
pub open spec fn running_max(x: spec_fn(int) -> f32, c: nat, t: nat) -> f32
    decreases t,
{
    if t == 0 {
        neg_inf()
    } else {
        fmax(running_max(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}

kernel fn tile_max(n: u32, scale: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf::<f32>(64);
    let mut m: f32 = uint_as_float(0xff80_0000);
    for t in 0..n
        invariant
            m == running_max(|i: int| fmul(old(x)[i], scale), (thread_idx() + 1) % 64, t as nat),
    {
        s[thread_idx()] = x[t * 64 + thread_idx()] * scale;
        sync_threads();
        m = m.max(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = m;
}
```

It is `gpu/tests/kernels/values/tiles.rs` with floats: `f32` in place of `u32`, a maximum in
place of a wrapping sum. The author writes what the author of `tiles` writes, the invariant
that says what the local holds (RFC 0007, kind C), and no footprint, phase or proof.

The host:

```rust
dev.upload(&x, 4, float_as_uint(1.5));     // column 4 of tile 0
dev.upload(&x, 68, float_as_uint(0.5));    // column 4 of tile 1
tile_max::launch(&mut dev, 1, 64, 2, 2.0, &x, &out);
assert(tile_max::out_cell(0, 3));          // thread 3 of block 0 folds column 4
proof {
    reveal_with_fuel(running_max, 3);
}
let r = uint_as_float(dev.download(&out, 3));
assert(r == fmax(fmax(neg_inf(), fmul(1.5f32, 2.0f32)), fmul(0.5f32, 2.0f32)));
```

The host knows which operations of the device were applied to which of its values, in which
order. It does not know that `r` is 3.0: nothing is assumed about what `fmul` and `fmax`
compute (RFC 0008). A host that claims the maximum taken in the other order is rejected
(`FN2`), although a device computes the same number for both.

`FT2` is this kernel and this host as the expansion is to write them, and it verifies against
the model as it is.

## What the author writes

### Cells with a type

`x: &Buf<f32>` is a buffer whose cells the kernel reads and writes as floats, and
`shared_buf::<f32>(n)` a shared array of floats. `&Buf` and `shared_buf(n)` stay what they
are, cells of `u32`; `&Buf<u32>` is another spelling of `&Buf`. A load `x[i]` from a float
buffer is an `f32`, a store to it takes an `f32`, and `cp_async` copies between two buffers
of the same cell type.

The type is a view that the kernel declares, not a type of the model. The model has one
`Buf`, whose cells are 32 bits; the kernel's field is `&Buf` and the host passes the `&Buf`
it allocated. That is sound because the two views have the same cells: a kernel that takes
`&Buf<f32>` reads the bits the host uploaded as a float, as a CUDA kernel that takes
`float *` does, and what the launch says afterwards is about those bits. The same buffer can
be `&Buf<f32>` for one kernel and `&Buf` for the next.

`uint_as_float(u)` and `float_as_uint(x)` (CUDA's `__uint_as_float` and `__float_as_uint`)
convert in a kernel body where the author wants the other view of a value: minus infinity
above is written by its bits. Float literals (`2.0`, `0.5f32`, `-1.0`) are constants that
Verus knows by their bits. A scalar parameter may be `f32`, as it may today.

Any other parameter of `Buf<..>` is refused by name; `typed-buffers` stays in
`gpu/x capabilities` for them. 16-bit data has its own part below. Cells of 8 and of 64 bits,
`f64` and signed integers are not proposed.

### Operations on floats

| the author writes | the expansion writes | in a specification | PTX |
|---|---|---|---|
| `a + b` | `f_add(a, b)` | `fadd(a, b)` | `add.f32` |
| `a - b` | `f_sub(a, b)` | `fsub(a, b)` | `sub.f32` |
| `a * b` | `f_mul(a, b)` | `fmul(a, b)` | `mul.f32` |
| `a / b` | `f_div(a, b)` | `fdiv(a, b)` | `div.f32` |
| `a.max(b)` | `f_max(a, b)` | `fmax(a, b)` | `max.f32` |
| `a.exp2()` | `f_exp2(a)` | `fexp2(a)` | `ex2.approx.f32` |
| `a.log2()` | `f_log2(a)` | `flog2(a)` | `lg2.approx.f32` |
| `a < b`, `b > a` | `f_lt(a, b)` | `flt(a, b)` | `setp.lt.f32` |

These are the operations the model names, in Rust's spelling, as `a.wrapping_add(b)` is for
integers.

The expansion has to rewrite them. Verus accepts Rust's `+` and `*` on `f32` and says
nothing about their results, not even that the same operands give the same result twice; a
kernel whose body keeps them cannot show that it stores what it promises (`FN1`).

The order is the order written. `a * x + y` is `f_add(f_mul(a, x), y)`: two instructions,
never one fused multiply-add, and nothing is reassociated. That is the rule for a backend in
`gpu/ASSUMPTIONS.md`, and it is what the names in the host's postcondition mean.

The inference does no arithmetic on floats. Two float values are the same when they are the
same operations on the same values; `fadd(a, b)` and `fadd(b, a)` are two values.

Everything else on floats is refused by name (a new capability, `float-operation`), because
the model has no name for it: `<=` and `>=` (not the negations of `>` and `<` when an
operand is a NaN), `==` and `!=`, the negation of a value, `min`, `abs`, `sqrt`, `mul_add`,
conversions to and from integers with `as`. Each would be one named function in the model,
which is the maintainer's to accept, and is proposed when a kernel needs it. Until then a
comparison with a float that is known by its bits can be written on the bits:
`float_as_uint(m) == 0xff80_0000` says exactly that `m` is minus infinity.

### Floats in specifications

Wherever a specification names a cell of a float buffer, the cell is an `f32`: `old(x)[i]`
and `entry(s)[i]` in an invariant or an assertion, `out[i]` and `at(s, p)[i]` in an
`ensures`. An `f32` parameter and a float literal are what they are in the body.

Operations are written with the model's names, as in `running_max` above. The expansion does
not rewrite operators in a specification, because it does not know the types there. `a + b`
on floats in a specification is Verus's own operator, about which nothing is known, so a
claim written with it cannot be proved. That is safe, and the message will not say why.

### The host's side

The host keeps the model's `Device`. It uploads a float with
`dev.upload(&x, i, float_as_uint(v))` and reads one with
`uint_as_float(dev.download(&out, i))`. What `launch` says about a cell of a float buffer is
about the cell as a float, in terms of the cells before as floats:

```rust
f32_of_bits(final(dev).mem(out.id(), t)) ==
    running_max(|i: int| fmul(f32_of_bits(old(dev).mem(x.id(), i)), scale), (t + 1) % 64, n)
```

## What the expansion writes

`FT1` (a float saxpy, `y[t] = a * x[t] + y[t]`) and `FT2` (the example) are what the
generator prints today for the same kernels over `u32` cells, changed by hand in these
places and no others:

- an `f32` parameter is a field of the kernel;
- the value of a store to a float buffer is the bits of a float, `f32_to_bits(..)`, and a
  cell of a float buffer is read through `f32_of_bits(..)`, in the value functions, in the
  invariant and in the postcondition;
- in the body a load from a float buffer goes through `uint_as_float`, a store through
  `float_as_uint`, and the operations are the model's;
- the lemma that says what the device holds afterwards calls the model's
  `lemma_f32_of_its_bits` once, to go from the bits in the cell to the float.

The footprints, the schedules, the race proofs, the proof of the promise of each phase and
the step from one block phase to the next are the text of the `u32` kernel: nothing in them
depends on what a cell holds. The body needs no float lemma, not even where a float is
loaded back from shared memory: `uint_as_float` says that the bits of its result are the
bits loaded, and two floats with the same bits are the same float for Verus.

In the inference, which is not trusted, a value gets a sort. A float value is a literal, an
`f32` parameter, a cell read as a float, an operation of the table on float values, a
choice between two of them, or what an invariant says a local holds. Storing a float gives
its bits, and bits read back as a float give the float that was stored.

The CUDA twin of a float kernel is printed with `float`. The reference is asked about races
only, as today.

## 16-bit data

No syntax is proposed. A buffer of 16-bit elements is a `&Buf` whose cells hold two elements
each, the one at the lower address in the lower half: element `e` of a word `w` is the
model's `half(w, e)`, which is how the tensor-core primitive already reads its operands.
That needs nothing new, and it is how the attention kernel this port aims at first moves its
16-bit data: between global and shared memory in groups of 8 and 16 bytes, and between
shared memory and registers as whole words. It touches a single 16-bit element only in a
register.

When this RFC was announced, 16-bit cells were said to be work in the expansion only. That
holds for `f32`, and for 16-bit data only in this packed form. A buffer whose cells are 16
bits wide cannot be a view of the model's `Buf`: the 16-bit view would number the cells of
the same memory differently, and a store to one element would be a store to half a cell. So
cells of 16 bits are a rule of the model (the width of a buffer's cells, fixed when it is
allocated). It gets an RFC of its own, with a prototype and attack kernels, if a kernel needs
to store one 16-bit element.

The model also has no conversion between `f32` and the 16-bit floats. A kernel needs one as
soon as it writes 16-bit output. They are named operations like those of RFC 0008, and
belong to the RFC that brings the tensor-core primitive into the kernel syntax.

## Not in this RFC

- What a result is as a number. The host learns operations and their order (RFC 0008).
- The tensor-core primitive in the kernel syntax, with registers that hold several words.
- A typed `Device` for the host (`dev.upload(&x, i, 2.0)`). It would change the model's
  `Buf` and `Device`, or wrap them.
- Loads at an index that was itself loaded, and zero fill of a copy.

## Stages

1. Typed cells and values: `&Buf<f32>`, `shared_buf::<f32>(n)`, `f32` parameters, locals
   and literals, the two conversions, the operations of the table. Their values are
   followed where those of `u32` are: a store of an expression of loads, an `ensures` with
   its proof, an invariant `local == e`. Cases in `gpu/tests/kernels` with their twins, and
   tamper experiments (an operation swapped for another, two operands exchanged, a
   conversion dropped).
2. Floats across lanes and under conditions: `shfl` and `shfl_xor` of an `f32`, which
   shuffle its bits, and `flt` in the condition of an access. A target is written by hand
   first, as here.

## For the maintainer to decide

1. **How a typed buffer is written.** Proposed: `x: &Buf<f32>` and `shared_buf::<f32>(n)`,
   as a view declared by the kernel, with the host passing the model's `&Buf`. The
   alternative is no typed buffers: the author converts at every access
   (`uint_as_float(x[i])`), and only the operations and their values are new.
2. **How an operation is written in the body.** Proposed: Rust's spelling, as in the table.
   The alternative is the model's functions written out (`f_add(f_mul(a, x[i]), y[i])`),
   which needs no rewriting and reads worse.
3. **How an operation is written in a specification.** Proposed: the model's names
   (`fadd(a, b)`), with no rewriting of operators there.
4. **What `launch` says about a float cell.** Proposed: the cell as a float
   (`f32_of_bits(dev.mem(..)) == e`). The alternative is the bits
   (`dev.mem(..) == f32_to_bits(e)`); the two say the same by the model's two lemmas, and
   with the second the host calls the lemma itself after a download.
5. **16-bit data.** Proposed: packed pairs in `u32` cells now, no cell type of 16 bits, and
   a model RFC for cells of 16 bits only when a kernel needs one.
