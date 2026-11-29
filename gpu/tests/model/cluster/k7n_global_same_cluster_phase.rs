// K7n  the kernel of K7 without its cluster barrier  -> rejected, twice
//
//   if (cluster.block_rank() == 0 && t == 0) flag[c] = 7 * c;
//   out[32 * b + t] = flag[c];                 // (K7 has a cluster.sync() before this line)
//
// The write of flag[c] and the reads are now in the same phases: a race inside the writing
// block (`race_free`) and a race between the two blocks of the cluster (`cluster_free`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct HandoffNoBarrier {
    pub flag: Buf,
    pub out: Buf,
}

impl Protocol for HandoffNoBarrier {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& l.cdim == 2
        &&& !self.flag.shared()
        &&& !self.out.shared()
        &&& self.flag.id() != self.out.id()
        &&& l.gdim <= self.flag.len()
        &&& 32 * l.gdim <= self.out.len()
        &&& 32 * l.gdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && buf == self.flag.id() && i == l.bidx / 2 && l.bidx % 2 == 0 && tid == 0
        ||| cp == 0 && buf == self.out.id() && i == 32 * l.bidx + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && buf == self.flag.id() && i == l.bidx / 2
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl ClusterProtocol for HandoffNoBarrier {
    // no distributed shared memory
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[cluster-race-free]
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for HandoffNoBarrier {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        let c = b / 2;
        if th.cluster_rank() == 0 && t == 0 {
            self.flag.write(c, c.wrapping_mul(7), th);
        }
        let v = self.flag.read(c, th);
        self.out.write(32 * b + t, v, th);
    }
}

} // verus!
