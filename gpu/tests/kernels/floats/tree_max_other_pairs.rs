// The kernel of tree_max.rs with a clause that pairs the cells otherwise, (0, 1) and (2, 3).
// On a device the maximum of four numbers does not depend on the pairing (without NaNs); the
// model gives `fmax` no law, so the clause does not follow from what the stores leave in
// memory, and it is rejected.
// CUDA:
//   __shared__ float s[4];
//   s[threadIdx.x] = x[threadIdx.x];
//   __syncthreads();
//   for (unsigned stride = 2; stride > 0; stride /= 2) {
//     if (threadIdx.x < stride) { s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + stride]); }
//     __syncthreads();
//   }
//   if (threadIdx.x == 0) { out[0] = s[0]; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn max4(x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= x.len(),
        1 <= out.len(),
    ensures
        out[0] == fmax(fmax(old(x)[0], old(x)[1]), fmax(old(x)[2], old(x)[3])) //~ ERROR[msg:this `ensures` clause of the kernel is not shown]
        by {
            assert forall|i: int| 0 <= i < 4 implies at(s, 1)[i] == old(x)[i] by {}
            assert forall|i: int| 0 <= i < 2 implies at(s, 2)[i] == fmax(at(s, 1)[i], at(s, 1)[i + 2]) by {}
            assert(at(s, 3)[0] == fmax(at(s, 2)[0], at(s, 2)[1]));
        },
{
    let s = shared_buf::<f32>(4);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    let mut stride: u32 = 2;
    while stride > 0 {
        if thread_idx() < stride {
            s[thread_idx()] = s[thread_idx()].max(s[thread_idx() + stride]);
        }
        sync_threads();
        stride = stride / 2;
    }
    if thread_idx() == 0 {
        out[0] = s[0];
    }
}

} // verus!
