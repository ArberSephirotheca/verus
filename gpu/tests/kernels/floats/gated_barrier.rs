// A barrier under a comparison of floats. Every thread of the block must take such a branch
// the same way. The condition compares a parameter with a literal, so it is the same in every
// thread, and the block's schedule of barriers names it: `flt(1.0f32, gain)`. The values are
// not followed through a barrier that not every launch executes, for floats as for integers.
// CUDA:
//   __shared__ float s[64];
//   float v = x[threadIdx.x];
//   if (gain > 1.0f) {
//     s[threadIdx.x] = v * gain;
//     __syncthreads();
//     v = s[(threadIdx.x + 1) % 64];
//   }
//   out[threadIdx.x] = v;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gated_rotate(gain: f32, x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        64 <= x.len(),
        64 <= out.len(),
{
    let s = shared_buf::<f32>(64);
    let mut v = x[thread_idx()];
    if gain > 1.0 {
        s[thread_idx()] = v * gain;
        sync_threads();
        v = s[(thread_idx() + 1) % 64];
    }
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let out = dev.alloc(64);
    gated_rotate::launch(&mut dev, 1, 64, 3.0, &x, &out);
}

} // verus!
