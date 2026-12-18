# RFC 0019: the square root

Status: proposed (2026-12-18). The maintainer has chosen the instruction: `sqrt.rn.f32`.
Nothing of this is in the model: the proposal is the three files of `gpu/proto/sqrt` that
have the names of trusted files, and what it was seen to do is in the same directory.

## The problem

The norm at the head of every layer of a decoder divides a row by the root of its mean
square. A kernel that says so is refused:

```rust
let r = (s / 32.0 + 0.000001).sqrt();          // s: the sum of the squares of the row
y[block_idx() * 32 + thread_idx()] = v / r * w[thread_idx()];
```

```
error: not supported in a kernel yet (capability `float-operation`): the method `sqrt` of
a float (the model names `max`, `exp2` and `log2`)
```

The same kernel without the root verifies and its launch says what it stored. The model has
no name for a root, so nothing can say which operation gave the cell.

## The proposal

One more operation on floats, in the form of the seven that are there:

```rust
/// `sqrt.rn.f32`
pub uninterp spec fn fsqrt(a: f32) -> f32;

#[verifier::external_body]
pub fn f_sqrt(a: f32) -> (r: f32)
    ensures
        r == fsqrt(a),
    opens_invariants none
{
    rt::f_sqrt(a)
}
```

with its instruction in the runtime of the device, `sqrt.rn.f32 {r}, {a};`, and its name
among the operations that the runtime of the host refuses to perform. That is all of it:
`diff gpu/lib/F gpu/proto/sqrt/F` for `gpu.rs` (the declaration, the function, and the
comment that lists the instructions), `rt_device.rs` (one line) and `rt_host.rs` (one
line). `gpu/tools/ptx.py` knows the instruction already.

What is assumed is what `gpu/ASSUMPTIONS.md` assumes of every float instruction: it is a
function of the bits of its operand, the same in every warp, block and launch of one device.
The result is named, not computed. No law is added: not that the root of 4 is 2, not that a
root times itself is the operand, not that a root is not a NaN.

PTX calls the instruction "IEEE 754 compliant", with `.rn` for "mantissa LSB rounds to
nearest even"; nvcc 13.3 compiles `sqrtf` to it. The other candidate, `rsqrt.approx.f32`
(`rsqrtf`), is one instruction where this is a root and a division, and PTX gives it a
relative error of up to 2^-22.9. A norm takes one root for a row, so the choice is not one of
speed; the maintainer chose the instruction whose result a processor can compute.

## What was seen

Against the proposal (`gpu/proto/sqrt/run.sh`):

| Item | | |
|---|---|---|
| `SP1` | a row divided by the root of a mean square, written against the model; the host learns `fdiv(x[3], fsqrt(fadd(m, eps)))` | 17 verified, 0 errors |
| `SN1` | the same, and the host claims the row divided by the mean square itself | rejected at the claim |
| `SV1` | six claims that no law supports, and `assert(false)` after a root | each rejected |

On a device of compute capability 11.0:

- `gpu/proto/sqrt/device.py sd1_root_on_a_device.rs --trace`: a `kernel fn` that calls
  `f_sqrt`, verified against the proposal (20 verified, 0 errors), compiled by rustc and run.
  The PTX has `sqrt.rn.f32` once in the body of the kernel and once in its entry. The host
  loaded the roots of 2, 9, 0.1 and of the float after 1 as `3fb504f3`, `40400000`,
  `3ea1e89b` and `3f800000`, which are the nearest floats to the roots.
- `gpu/probes/sqrt.cu` (the record `gpu/probes/observed/sqrt.txt`, compared by the step
  `probes`): the instruction on all 2^32 floats, twice, the second time with every operand
  in another thread of another block. No operand got two results. No operand got a result
  that differs from the processor's `sqrtf` where one of the two is a number. Where both are
  a NaN (2,155,872,252 operands: the negative ones and the NaNs) the bits differ, as they do
  for the other operations.

Not run against the proposal: the suites of the model and of the kernel syntax
(`run.sh --model`, `--kernels`). The proposal removes nothing and changes no rule; they run
when the change enters the model.

## What follows once it is accepted

1. The three files change as above, `gpu/ASSUMPTIONS.md` names the root among the float
   instructions and the probe among what was seen, and the three items move to
   `gpu/tests/model`.
2. A `kernel fn` writes `x.sqrt()`. The expansion rewrites it to `f_sqrt` and follows it as
   `fsqrt`, the CUDA twin has `sqrtf`, and the erasure check gets its rule (`erase.rs` is
   pinned, so that line is the maintainer's to accept with the rest). Cases: the norm as it
   was refused above, with a host that learns a cell, and the same with a claim of another
   operand.
