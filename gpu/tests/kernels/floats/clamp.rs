// A comparison of floats is a condition that the inference knows (stage 2 of gpu/rfcs/0011):
// it has the name that the model gives the device's comparison, `flt(a, b)`, and no law. The
// value of the store is chosen by two comparisons, and the host learns it in those terms:
// `out[t] == if flt(hi, c) { hi } else { c }` with `c == if flt(x[t], lo) { lo } else { x[t] }`.
// It does not learn which way a comparison went: the model does not say whether 1.5 < 2.0.
// `v > hi` is the device's `hi < v`.
// CUDA:
//   float v = x[threadIdx.x];
//   if (v < lo) v = lo;
//   if (v > hi) v = hi;
//   out[threadIdx.x] = v;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn clamp(lo: f32, hi: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let mut v = x[thread_idx()];
    if v < lo {
        v = lo;
    }
    if v > hi {
        v = hi;
    }
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    clamp::launch(&mut dev, 1, 2, 2.0, 8.0, &x, &out);
    assert(clamp::out_cell(0, 1));  // block 0, thread 1
    let r = uint_as_float(dev.download(&out, 1));
    let ghost c = if flt(1.5f32, 2.0f32) { 2.0f32 } else { 1.5f32 };
    assert(r == if flt(8.0f32, c) { 8.0f32 } else { c });
}

} // verus!
