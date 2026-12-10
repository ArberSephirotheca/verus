// The kernel of clamp.rs with a host that claims the second comparison the other way round:
// `c < 8.0` where the device asked `8.0 < c`. The model gives `flt` no law, so the one says
// nothing about the other, and the claim is not what the launch says.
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
    assert(r == if flt(c, 8.0f32) { c } else { 8.0f32 }); //~ ERROR[msg:assertion failed]
}

} // verus!
