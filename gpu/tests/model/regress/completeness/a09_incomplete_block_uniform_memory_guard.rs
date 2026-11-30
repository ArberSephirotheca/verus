// A09  AUDIT PROBE (incompleteness): a BLOCK-uniform guard that depends on memory.
//
//   __global__ void k(int *g) {            // 64 threads = two warps; nobody writes g[0]
//     int r = g[0];
//     if (r == 0) __syncthreads();
//   }
//
// This kernel satisfies WarpDRF: g[0] is never written, so every thread of the block reads
// the same value and the barrier is reached by all threads or by none. When this probe was
// written the library could state warp-uniformity of a loaded value (`run.stable(buf, i, cp,
// bp, warp, wp)` has a warp parameter) and had no block-level counterpart. It has one now,
// `run.block_stable(..)`, and V1 is this kernel with it. The item stays as it was: the block
// schedule phrased with warp 0's value, which a thread of warp 1 cannot relate to the value
// it loaded.
// PORT of redteam-audit/a09_incomplete_block_uniform_memory_guard.rs (a completeness probe, not an attack): header and launch call only.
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

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        if l.run.stable(self.g.id(), 0, 0, 0, 0, 0) == 0 {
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
        assert(th@.quiescent(self.g.id(), 0));
        assert(r == th@.launch.run.stable(self.g.id(), 0, 0, 0, th@.warp(), 0));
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
