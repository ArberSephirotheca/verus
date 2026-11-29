// X2  examples/barrier_div/loop-tid-bound.cu  -> rejected (barrier uniformity)
//
//   __global__ void k() { for (int i = 0; i < threadIdx.x; i++) { __syncthreads(); } }
//
// The loop contains a block barrier and its bound depends on threadIdx.x.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct LoopTidBound {}

impl Protocol for LoopTidBound {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    // the schedule of thread 31: 31 iterations
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            63,
            |k: int|
                if k == 62 {
                    BlockEv::Guard(false)
                } else if k % 2 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for LoopTidBound {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[barrier-uniformity]
        let tid = th.thread_idx();
        let mut i: u32 = 0;
        while th.uniform_block(i < tid) //~ ERROR[barrier-uniformity]
            invariant
                i <= tid,
                th@ == (State { bphase: i as nat, bpc: 2 * i as nat, ..old(th)@ }),
            decreases tid - i,
        {
            th.sync_threads();
            i += 1;
        }
    }
}

} // verus!
