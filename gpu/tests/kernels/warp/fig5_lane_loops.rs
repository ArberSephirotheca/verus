// Paper benchmark B9p, WarpDRF Figure 5: a reduction inside loops whose bounds depend on
// the lane.
//   int bound = tid < 16 ? 2 : 4;
//   for (int outer = 0; outer < bound; ++outer)
//     for (int inner = 0; inner < bound; ++inner)
//       result[(outer * 4 + inner) * 32 + tid] = warp_count(true);
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn lane_loops(result: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        512 <= result.len(),
{
    let bound = if thread_idx() < 16 { 2 } else { 4 };
    for outer in 0..bound { //~ ERROR[msg:this loop contains a barrier or a warp collective, so every thread of the warp must ru]
        for inner in 0..bound {
            result[(outer * 4 + inner) * 32 + thread_idx()] = reduce_sum(1);
        }
    }
}

} // verus!
