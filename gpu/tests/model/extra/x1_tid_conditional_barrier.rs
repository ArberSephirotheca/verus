// X1  examples/barrier_div/tid-conditional.cu  -> rejected (barrier uniformity)
//
//   __global__ void k() { if (threadIdx.x < 17) { __syncthreads(); } }
//
// "Only threads with tid.x < 17 reach the __syncthreads(); the remaining 15 threads (out of
// a 32-thread block) skip it." The guard of a block barrier must be block-uniform.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TidConditional {}

impl Protocol for TidConditional {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Guard(true), BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for TidConditional {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[barrier-uniformity]
        let tid = th.thread_idx();
        if th.uniform_block(tid < 17) { //~ ERROR[barrier-uniformity]
            th.sync_threads();
        }
    }
}

} // verus!
