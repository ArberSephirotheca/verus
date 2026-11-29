// Paper benchmark X10: an output index that depends on the result of a full-warp reduction.
//   int nex_prev = warp_reduce_sum(counts[threadIdx.x]);   // the same value in every lane
//   ids_dst[nex_prev + threadIdx.x] = threadIdx.x;
// The result is the same in every lane, so the indices differ by the thread index. The
// model can say so (tests/model/extra/x10_reduce_result_index.rs); the inference treats the
// result of a collective as a value it does not know.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn ids(counts: &Buf, ids_dst: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        32 <= counts.len(),
        1056 <= ids_dst.len(),
{
    let nex_prev = reduce_sum(counts[thread_idx()]);
    if nex_prev < 1024 {
        ids_dst[nex_prev + thread_idx()] = thread_idx(); //~ ERROR[msg:can touch the same cell of `ids_dst` from two threads in the same phase]
    }
}

} // verus!
