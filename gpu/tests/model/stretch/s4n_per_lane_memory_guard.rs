// S4n  negative twin of S4: the guard depends on memory that is NOT warp-uniform  -> rejected
//
//   int r = g[tid];              // each lane reads its own cell
//   if (r == 0) { warp_sync(); }
//
// The lanes read different cells, so their guards may differ. The contract tries the same
// schedule as S4 phrased on g[0]; lanes other than 0 cannot show their guard equals it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct PerLaneGuard {
    pub g: Buf,
}

impl Protocol for PerLaneGuard {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 32
        &&& 32 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.g.id() && i == tid
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.run.stable(self.g.id(), 0, 0, 0, warp, 0) == 0 {
            seq![WarpEv::Guard(true), WarpEv::Sync]
        } else {
            seq![WarpEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for PerLaneGuard {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let tid = th.thread_idx();
        let r = self.g.read(tid, th);
        assert(th@.quiescent(self.g.id(), tid as int));
        if th.uniform_warp(r == 0) { //~ ERROR[participation]
            th.sync_warp(); //~ ERROR?[participation]
        }
    }
}

} // verus!
