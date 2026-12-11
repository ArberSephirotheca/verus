// To 16 bits and back. The kernel converts each float to BF16 and the pattern to a float
// again, and the launch says exactly that: y[i] is `f32_of_bf16(bf16_of_f32(x[i]))`. The
// host claims that it got its float back. The model has no law between the two conversions
// (most floats do not survive the way), so the claim is rejected.
// CUDA:
//   y[i] = __bfloat162float(__float2bfloat16(x[i]));        (unsigned i = threadIdx.x)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn round_trip(x: &Buf<f32>, y: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
{
    y[thread_idx()] = bf16_to_f(f_to_bf16(x[thread_idx()]));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    round_trip::launch(&mut dev, 1, 2, &x, &y);
    assert(round_trip::y_cell(0, 1));
    let r = uint_as_float(dev.download(&y, 1));
    assert(r == f32_of_bf16(bf16_of_f32(1.5f32)));
    assert(r == 1.5f32);  //~ ERROR[msg:assertion failed]
}

} // verus!
