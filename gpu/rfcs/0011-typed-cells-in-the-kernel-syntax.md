# RFC 0011: typed cells and float values in the kernel syntax

Status: accepted by the maintainer (2026-12-10), with all five choices as proposed: typed
buffers written `&Buf<f32>` and `shared_buf::<f32>(n)`, operations in Rust's spelling in a
body and by the model's names in a specification, `launch` stating a float cell as a float,
and 16-bit data as packed pairs. Both stages are in the expansion (`source/gpu_kernel`); the
cases are `gpu/tests/kernels/floats`, and the targets that were written by hand are items of
the model (`FT1` to `FT5`, `FN1` to `FN3`). Nothing in the trusted model changed. This file
keeps what is not built, and two points where the build differs from the accepted text.

## What is built

```rust
kernel fn tile_max(n: u32, scale: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires grid_dim() == 1, block_dim() == 64, n <= 1000, n * 64 <= x.len(), 64 <= out.len(),
{
    let s = shared_buf::<f32>(64);
    let mut m: f32 = uint_as_float(0xff80_0000);           // minus infinity, by its bits
    for t in 0..n
        invariant m == running_max(|i: int| fmul(old(x)[i], scale), (thread_idx() + 1) % 64, t as nat),
    {
        s[thread_idx()] = x[t * 64 + thread_idx()] * scale;
        sync_threads();
        m = m.max(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    out[thread_idx()] = m;
}
```

A buffer of `f32` cells is a view that the kernel declares: the kernel's field is the
model's `&Buf`, and the host passes the `&Buf` it allocated. A load from it is an `f32` and
a store to it takes one. A parameter, a local and a literal may be `f32`.

| the author writes | the expansion writes | in a specification | PTX |
|---|---|---|---|
| `a + b`, `a += b` | `f_add(a, b)` | `fadd(a, b)` | `add.f32` |
| `a - b`, `a -= b` | `f_sub(a, b)` | `fsub(a, b)` | `sub.f32` |
| `a * b`, `a *= b` | `f_mul(a, b)` | `fmul(a, b)` | `mul.f32` |
| `a / b`, `a /= b` | `f_div(a, b)` | `fdiv(a, b)` | `div.f32` |
| `a.max(b)` | `f_max(a, b)` | `fmax(a, b)` | `max.f32` |
| `a.exp2()` | `f_exp2(a)` | `fexp2(a)` | `ex2.approx.f32` |
| `a.log2()` | `f_log2(a)` | `flog2(a)` | `lg2.approx.f32` |
| `a < b`, `b > a` | `f_lt(a, b)` | `flt(a, b)` | `setp.lt.f32` |
| `uint_as_float(u)` | the same | `f32_of_bits(u)` | the same bits |
| `float_as_uint(x)` | the same | `f32_to_bits(x)` | the same bits |
| `shfl(x, l)`, `shfl_xor(x, m)` | `uint_as_float(th.shfl(float_as_uint(x), l))` | | the same bits |

The order is the order written, nothing is reassociated, and the inference does no
arithmetic on floats: `fadd(a, b)` and `fadd(b, a)` are two values. Every other operation
on floats is refused under the name `float-operation`, and a buffer of other cells under
`typed-buffers` (`gpu/x capabilities`).

The values of floats are followed where those of `u32` are: through a store of an
expression of loads, an asynchronous copy, a branch on a condition the inference knows, an
`ensures` with its proof, and an invariant `local == e`. In a specification a cell of a
float buffer is an `f32` (`old(x)[i]`, `entry(s)[i]`, `out[i]`, `at(s, p)[i]`). The host
uploads `float_as_uint(v)` and reads `uint_as_float(dev.download(&out, i))`; `launch` says

```rust
f32_of_bits(final(dev).mem(out.id(), t)) ==
    running_max(|i: int| fmul(f32_of_bits(old(dev).mem(x.id(), i)), scale), (t + 1) % 64, n)
```

### Comparisons, bits and lanes (stage 2)

A comparison of floats is a condition with the name the model gives the device's comparison,
`flt(a, b)`, as an operation is a value with the name of the device's operation:

```rust
let mut v = x[thread_idx()];
if v < lo { v = lo; }
if v > hi { v = hi; }                      // the device's `hi < v`
out[thread_idx()] = v;
```

```rust
f32_of_bits(final(dev).mem(out.id(), t)) == if flt(hi, c) { hi } else { c }
    // with c == if flt(x[t], lo) { lo } else { x[t] }, `x` as it was before
```

The host learns the value in terms of the comparisons, not which way one went: `flt` has no
law, it is not decided for two literals, and `flt(a, b)` says nothing about `flt(b, a)`
(`floats/clamp.rs`, `floats/clamp_other_way.rs`). It is a condition like another:

- Of a branch with a barrier or a warp collective, where every thread of the block (lane of
  the warp) must decide alike. A comparison of parameters, of literals, and of a cell that
  all of them load and no thread stores to is such a condition (`floats/gated_barrier.rs`,
  `floats/warp_gate.rs`); a comparison of what each thread loaded from its own cell is
  refused (`floats/barrier_under_loaded_float.rs`, and the model item `FN3`: an expansion
  that claimed the comparison of thread 0 for the block is rejected by the model).
- Of a store. A store under a condition that depends on memory is safe, and what it leaves
  is not followed, for floats as for integers (`floats/compare.rs`).

The bits of a float (`float_as_uint(x)`) are an integer value like another, also where an
operation computed the float (`floats/bits_condition.rs`).

What a loop invariant says a local holds (RFC 0007, kind C) is a value and not a place. A
condition on it chooses between values, and the host learns the choice:

```rust
let mut r = m;                             // `m == running_max(..)` by the loop's invariant
if float_as_uint(m) == 0xff80_0000 { r = fallback[thread_idx()]; }
out[thread_idx()] = r;
```

For the protocol such a condition, or an index that depends on the local, is one that is not
known: the load under it may happen (`floats/masked_max.rs`,
`floats/masked_max_no_fallback.rs`). A store under it is not followed, and an invariant that
names memory holds only in a kernel that is followed: such a kernel is rejected at its
invariant, as before. Until stage 2 one such condition or index made the inference give up
every invariant of the kernel, for integers too, and the kernel above was rejected at its
invariant.

A shuffle of a float carries its bits. What the other lane sent is not followed, for a float
as for an integer (`floats/lanes.rs`).

## Where the build differs from the accepted text

The maintainer confirmed both (2026-12-10).

1. **Bits that no float operation computed are stated as bits.** Where a kernel stores to a
   float buffer what it loaded from a cell, or an integer read as a float
   (`y[i] = x[i]`, `y[i] = uint_as_float(raw[i])`), `launch` says
   `final(dev).mem(y.id(), i) == old(dev).mem(x.id(), i)`, not the equation between the two
   cells read as floats. The first implies the second and not the other way round without
   the model's lemma, and with it a host that uploaded the bits of `2.0` learns that it
   reads `2.0` (`floats/bits.rs`). A cell that holds a computed float is stated as a float,
   as accepted.
2. **No tamper experiment drops a conversion.** An expansion without one of the two
   conversions does not type-check, so Rust refuses it before the model is asked. The
   experiments are instead: an operation said to be another, operands exchanged, a float
   local said to hold another column, a comparison said to be the one with its operands
   exchanged, and a barrier declared under the exchanged comparison (`gpu/tools/tamper.py`,
   the experiments whose names begin with `float-`).

(Until stage 2 there was a third: the bits of a computed float did not reach the protocol.
They do now.)

## Not built

Each of these would be one named function or one rule in the model, which is the
maintainer's to accept, and is proposed when a kernel needs it.

- A further operation: `<=`, `>=`, `==`, `!=`, the negation of a value, `min`, `abs`, `sqrt`,
  `mul_add`, a conversion to or from an integer with `as`. `<=` is not the negation of `>`
  when an operand is a NaN.
- The sum of floats across the lanes of a warp (`reduce_sum`). The model's sum is of
  integers and wraps; in which order a device adds 32 floats is for a rule to say
  (`unsupported/float_reduce.rs`).

## 16-bit data

No syntax is proposed. A buffer of 16-bit elements is a `&Buf` whose cells hold two elements
each, the one at the lower address in the lower half: element `e` of a word `w` is the
model's `half(w, e)`, which is how the tensor-core primitive already reads its operands.
That needs nothing new, and it is how the attention kernel this port aims at first moves its
16-bit data: between global and shared memory in groups of 8 and 16 bytes, and between
shared memory and registers as whole words. It touches a single 16-bit element only in a
register.

A buffer whose cells are 16 bits wide cannot be a view of the model's `Buf`: the 16-bit view
would number the cells of the same memory differently, and a store to one element would be a
store to half a cell. So cells of 16 bits are a rule of the model (the width of a buffer's
cells, fixed when it is allocated). It gets an RFC of its own, with a prototype and attack
kernels, if a kernel needs to store one 16-bit element.

The model also has no conversion between `f32` and the 16-bit floats. A kernel needs one as
soon as it writes 16-bit output. They are named operations like those of RFC 0008, and
belong to the RFC that brings the tensor-core primitive into the kernel syntax.

## Not in this RFC

- What a result is as a number. The host learns operations and their order (RFC 0008).
- The tensor-core primitive in the kernel syntax, with registers that hold several words.
- A typed `Device` for the host (`dev.upload(&x, i, 2.0)`). It would change the model's
  `Buf` and `Device`, or wrap them.
- Loads at an index that was itself loaded, and zero fill of a copy.

## The reference

The twin of a float kernel is printed with `float`, CUDA's `fmaxf`, `exp2f` and `log2f`, and
`__uint_as_float` and `__float_as_uint`. faial-subgroup reads these twins and is asked about
races only, as for every case; where a case has a twin, the port's protocol gives the
recorded events on every recorded launch. The tool that compares the events does not compute
with floats: a comparison of floats is a condition that may hold, for both sides.

The reference takes a `float` parameter, and a `float` that a thread loaded, as a value that
two threads may have differently. It therefore reports a barrier or a collective under a
comparison of such floats as not uniform, where the port shows that every thread decides
alike (`gpu/tests/kernels/DISAGREEMENTS.md`, rows `KFP15` and `KFP18`, both confirmed as
limitations of the reference).
