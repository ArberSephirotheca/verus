// V1  a BLOCK-uniform guard that depends on memory  -> verifies
//
//   __global__ void k(int *g) {            // 64 threads = two warps; nobody writes g[0]
//     int r = g[0];
//     if (r == 0) __syncthreads();
//   }
//
// The kernel of A09. Nobody writes g[0], so every thread of the block loads the same value
// and the barrier is reached by all threads or by none. The block schedule is phrased with
// the value the cell has for the whole block during block phase 0, `run.block_stable(..)`:
// it has no warp parameter, so the two warps agree on it. (A09 phrases the schedule with
// warp 0's value `run.stable(..)`, which a thread of warp 1 cannot relate to its own.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct BlockGuard {
    pub g: Buf,
}

impl Protocol for BlockGuard {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 64
        &&& 1 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.g.id() && i == 0
    }

    // the guard is `g[0] == 0`, evaluated on the value g[0] has during block phase 0
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        if l.run.block_stable(self.g.id(), 0, 0, 0) == 0 {
            seq![BlockEv::Guard(true), BlockEv::Sync]
        } else {
            seq![BlockEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for BlockGuard {
    fn body(&self, th: &mut Thread<Self>) {
        let r = self.g.read(0, th);
        assert(th@.block_quiescent(self.g.id(), 0));
        if th.uniform_block(r == 0) {
            th.sync_threads();
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc(1);
    let k = BlockGuard { g };
    launch(&mut dev, &k, 64);
}

} // verus!
