// 16-bit input: a buffer of BF16 values, two to a cell, read as floats. `bf16_to_f` is the
// device's `cvt.f32.bf16`: it takes a pattern of 16 bits, and its result is named
// (`f32_of_bf16`). The kernel takes the half with Rust's own operators (`w & 0xffff`,
// `w >> 16`), and the launch states it as the model's `half(w, e)`. The host learns that y[3]
// holds a times the float that the upper half of x[1] stands for, for the x it uploaded.
// CUDA:
//   __nv_bfloat162 w = x[i / 2];
//   y[i] = a * __bfloat162float(i % 2 ? w.y : w.x);        (unsigned i = threadIdx.x)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn widen(a: f32, x: &Buf, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= 2 * x.len(),
        block_dim() <= y.len(),
{
    let i = thread_idx();
    let w = x[i / 2];
    let h = if i % 2 == 0 { w & 0xffff } else { w >> 16 };
    y[i] = a * bf16_to_f(h);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(4);
    dev.upload(&x, 1, 0x4000_3f80);  // two BF16 patterns in one cell
    widen::launch(&mut dev, 1, 4, 2.0, &x, &y);
    assert(widen::y_cell(0, 3));
    let r = uint_as_float(dev.download(&y, 3));
    proof {
        assert(half(0x4000_3f80u32, 1) == 0x4000) by (compute);
    }
    assert(r == fmul(2.0f32, f32_of_bf16(0x4000)));
}

} // verus!
