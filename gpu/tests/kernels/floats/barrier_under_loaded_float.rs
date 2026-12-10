// The kernel of gated_barrier.rs with the barrier under the comparison of the float that the
// thread loaded. Two threads load two cells, so one may wait at the barrier while the other
// never arrives.
// CUDA:
//   float v = x[threadIdx.x];
//   if (v > 1.0f) { s[threadIdx.x] = v * gain; __syncthreads(); v = s[(threadIdx.x + 1) % 64]; }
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
    if v > 1.0 { //~ ERROR[msg:its condition depends on the thread index]
        s[thread_idx()] = v * gain;
        sync_threads();
        v = s[(thread_idx() + 1) % 64];
    }
    out[thread_idx()] = v;
}

} // verus!
