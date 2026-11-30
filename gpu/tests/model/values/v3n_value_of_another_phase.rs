// V3n  the value a cell had in ANOTHER block phase is used for a barrier guard  -> rejected
//
//   __global__ void k(int *g) {              // one block of 64 threads
//     __syncthreads();
//     if (threadIdx.x == 0) g[0] = 1;        // block phase 1
//     __syncthreads();
//     int r = g[0];                          // block phase 2
//     if (r == 0) __syncthreads();
//   }
//
// The kernel is fine. The CONTRACT is wrong: it phrases the guard with the value g[0] had in
// block phase 0, before thread 0's store. The load happens in block phase 2 and is given
// `run.block_stable(g, 0, 0, 2)`, a different value: the block-level value is indexed by its
// phase, so a store in between separates the two.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct StalePhase {
    pub g: Buf,
}

impl Protocol for StalePhase {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 64
        &&& 1 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 1 && tid == 0 && buf == self.g.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 2 && buf == self.g.id() && i == 0
    }

    // WRONG: the value of block phase 0
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        if l.run.block_stable(self.g.id(), 0, 0, 0) == 0 {
            seq![BlockEv::Sync, BlockEv::Sync, BlockEv::Guard(true), BlockEv::Sync]
        } else {
            seq![BlockEv::Sync, BlockEv::Sync, BlockEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for StalePhase {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[barrier-uniformity]
        let tid = th.thread_idx();
        th.sync_threads();
        if tid == 0 {
            self.g.write(0, 1, th);
        }
        th.sync_threads();
        let r = self.g.read(0, th);
        assert(th@.block_quiescent(self.g.id(), 0));
        if th.uniform_block(r == 0) { //~ ERROR[barrier-uniformity]
            th.sync_threads(); //~ ERROR?[barrier-uniformity]
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc(1);
    let k = StalePhase { g };
    launch(&mut dev, &k, 64);
}

} // verus!
