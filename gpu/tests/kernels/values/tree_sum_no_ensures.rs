// The tree reduction of tree_sum.rs without an `ensures`. The kernel is checked as any
// other, and in every round its threads keep the promise of the phase; the launch says
// nothing about what `out` holds (the documentation of `launch` says why).
// CUDA:
//   __shared__ unsigned s[8];
//   s[threadIdx.x] = x[threadIdx.x];
//   __syncthreads();
//   for (unsigned stride = 4; stride > 0; stride /= 2) {
//     if (threadIdx.x < stride) { s[threadIdx.x] += s[threadIdx.x + stride]; }
//     __syncthreads();
//   }
//   if (threadIdx.x == 0) { out[0] = s[0]; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn sum8(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        8 <= x.len(),
        1 <= out.len(),
{
    let s = shared_buf(8);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    let mut stride: u32 = 4;
    while stride > 0 {
        if thread_idx() < stride {
            s[thread_idx()] = s[thread_idx()].wrapping_add(s[thread_idx() + stride]);
        }
        sync_threads();
        stride = stride / 2;
    }
    if thread_idx() == 0 {
        out[0] = s[0];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(1);
    dev.upload(&x, 3, 4);
    sum8::launch(&mut dev, 1, 8, &x, &out);
    // nothing is said about `out`; `x`, which the kernel has no store to, is as it was
    let a = dev.download(&x, 3);
    assert(a == 4);
}

} // verus!
