// Paper benchmark B6x: the kernel of shuffle_syncwarp.rs launched with up to 64 threads.
// A warp barrier orders the threads of one warp only: thread 0's store and a load by a
// thread of the second warp are not ordered.
//@ oracle: --subgroup-size=32 --block-dim=64
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn syncwarp_orders_memory_after_shuffle(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= output.len(),
{
    let scratch = shared_buf(1);
    if thread_idx() == 0 {
        scratch[0] = thread_idx(); //~ ERROR[msg:can touch the same cell of `scratch` from two threads in the same phase]
    }
    let value = shfl(thread_idx(), 0);
    sync_warp();
    output[thread_idx()] = scratch[0].wrapping_add(value);
}

} // verus!
