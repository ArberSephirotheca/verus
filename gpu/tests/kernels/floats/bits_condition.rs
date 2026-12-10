// The bits of a float that an operation computed, in a condition. The kernel replaces one
// bit pattern of the product (the quiet NaN 0x7fc00000) by zero. `float_as_uint(v)` is an
// integer value like another, so the comparison is a condition the inference knows, and the
// host learns `out[t] == if f32_to_bits(p) == 0x7fc00000 { 0.0 } else { p }` for the device's
// product `p == fmul(x[t], a)`.
// CUDA:
//   float v = x[threadIdx.x] * a;
//   float r = v;
//   if (__float_as_uint(v) == 0x7fc00000) r = 0.0f;
//   out[threadIdx.x] = r;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn mask_nan(a: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    let v = x[thread_idx()] * a;
    let mut r = v;
    if float_as_uint(v) == 0x7fc0_0000 {
        r = 0.0;
    }
    out[thread_idx()] = r;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    mask_nan::launch(&mut dev, 1, 2, 2.0, &x, &out);
    assert(mask_nan::out_cell(0, 1));  // block 0, thread 1
    let r = uint_as_float(dev.download(&out, 1));
    let ghost p = fmul(1.5f32, 2.0f32);
    assert(r == if f32_to_bits(p) == 0x7fc0_0000 { 0.0f32 } else { p });
}

} // verus!
