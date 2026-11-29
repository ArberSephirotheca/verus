// Figure 1 with the fix llama.cpp merged: a warp barrier before the loads.
//   if (threadIdx.x % 2 == 0) shared[threadIdx.x / 2] = threadIdx.x;
//   int head = __shfl_sync(0xffffffff, threadIdx.x, 0);
//   __syncwarp();
//   if (threadIdx.x < 16) ids[threadIdx.x] = shared[threadIdx.x] + head;
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn mm_ids(ids: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        16 <= ids.len(),
{
    let shared = shared_buf(16);
    if thread_idx() % 2 == 0 {
        shared[thread_idx() / 2] = thread_idx();
    }
    let head = shfl(thread_idx(), 0);
    sync_warp();
    if thread_idx() < 16 {
        ids[thread_idx()] = shared[thread_idx()].wrapping_add(head);
    }
}

} // verus!
