// Paper benchmark X7: a warp barrier in a block of several warps.
//   __shared__ int row[32];                           // one cell per warp
//   int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
//   if (lane == 0) row[warp] = 7 * warp;              // lane 0 publishes
//   __syncwarp();
//   out[threadIdx.x] = row[warp];                     // every lane of the warp reads
// Two threads of one warp are ordered by the warp barrier; two threads of different warps
// never touch the same cell.
//@ oracle: --subgroup-size=32 --block-dim=128
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn per_warp_broadcast(out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= out.len(),
{
    let row = shared_buf(32);
    let warp = thread_idx() / 32;
    let lane = thread_idx() % 32;
    if lane == 0 {
        row[warp] = warp.wrapping_mul(7);
    }
    sync_warp();
    out[thread_idx()] = row[warp];
}

} // verus!
