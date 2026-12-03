// GN8 rejected. Why a thread can never take its block's view for memory: it would have to
// load a cell that another block stores to, and Condition 1 between blocks forbids that
// kernel. Every block stores to out[blockIdx], and the blocks other than block 0 load out[0].
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Neighbour {
    pub out: Buf,
}

impl Protocol for Neighbour {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim <= self.out.len() && !self.out.shared()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && tid == 0 && buf == self.out.id() && i == l.bidx
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && tid == 1 && l.bidx != 0 && buf == self.out.id() && i == 0
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Neighbour {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for Neighbour {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.out.write(th.block_idx(), 1, th);
        }
        if tid == 1 && th.block_idx() != 0 {
            let r = self.out.read(0, th);
        }
    }
}

} // verus!
