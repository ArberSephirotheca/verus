// WarpDRF paper, Figure 1 (the llama.cpp mm_ids_helper pattern):
//   if (threadIdx.x % 2 == 0) shared[threadIdx.x / 2] = threadIdx.x;
//   int head = __shfl_sync(0xffffffff, threadIdx.x, 0);
//   if (threadIdx.x < 16) ids[threadIdx.x] = shared[threadIdx.x] + head;
// Lane 2 stores shared[1] and lane 1 loads shared[1] in the same phase.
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
        shared[thread_idx() / 2] = thread_idx(); //~ ERROR[msg:can touch the same cell of `shared` from two threads in the same phase]
    }
    let head = shfl(thread_idx(), 0);
    if thread_idx() < 16 {
        ids[thread_idx()] = shared[thread_idx()].wrapping_add(head);
    }
}

} // verus!
