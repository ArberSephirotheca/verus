// The same bits as the other type. A cell holds 32 bits; `float_as_uint(x)` and
// `uint_as_float(u)` are the model's two conversions, which change no bit. A kernel may keep
// the bits of a float in a buffer of `u32` cells, and read a `u32` cell as a float: the host
// learns the bits (`f32_to_bits`) in the one case and the float in the other.
// CUDA:
//   bits[threadIdx.x] = __float_as_uint(x[threadIdx.x] * 2.0f);     (unsigned *bits)
//   y[threadIdx.x] = __uint_as_float(raw[threadIdx.x]);             (unsigned *raw, float *y)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn bits(x: &Buf<f32>, raw: &Buf, bits: &Buf, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= raw.len(),
        block_dim() <= bits.len(),
        block_dim() <= y.len(),
{
    bits[thread_idx()] = float_as_uint(x[thread_idx()] * 2.0);
    y[thread_idx()] = uint_as_float(raw[thread_idx()]);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let raw = dev.alloc(2);
    let bits = dev.alloc(2);
    let y = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    dev.upload(&raw, 1, 0x4000_0000);
    bits::launch(&mut dev, 1, 2, &x, &raw, &bits, &y);
    assert(bits::bits_cell(0, 1));
    assert(bits::y_cell(0, 1));
    let b = dev.download(&bits, 1);
    assert(b == f32_to_bits(fmul(1.5f32, 2.0f32)));
    let r = uint_as_float(dev.download(&y, 1));
    assert(r == 2.0f32);  // 0x4000_0000 are the bits of 2.0
}

} // verus!
