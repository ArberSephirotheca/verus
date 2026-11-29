// K5n  the kernel of K1 without its last cluster barrier  -> rejected: the memory may be gone
//
//   answer[t] = 2 * in[32 * b + t] + 1;
//   cluster.sync();
//   for (unsigned r = 0; r < cluster.dim_blocks().x; r++)
//     acc += cluster.map_shared_rank(answer, r)[t];
//   out[32 * b + t] = acc;
//   // (K1 ends with a second cluster.sync())
//
// There is no data race: every write of `answer` is before the barrier and every load after
// it. But a block that has finished its loads returns, and its shared memory goes with it,
// while a slower block may still be loading from it. PTX: "the peer CTA hasn't exited before
// completing the shared memory operation". A load must have a cluster barrier after it; the
// contract promises one barrier (`csyncs`), and it is already behind the loads.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct NoFinalBarrier {
    pub input: Buf,
    pub out: Buf,
    pub answer: Buf,  // __shared__ unsigned answer[32]
}

impl Protocol for NoFinalBarrier {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.answer.shared()
        &&& !self.input.shared()
        &&& !self.out.shared()
        &&& self.input.id() != self.out.id()
        &&& 32 <= self.answer.len()
        &&& 32 * l.gdim <= self.input.len()
        &&& 32 * l.gdim <= self.out.len()
        &&& 32 * l.gdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && buf == self.answer.id() && i == tid
        ||| cp == 1 && buf == self.out.id() && i == 32 * l.bidx + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && buf == self.input.id() && i == 32 * l.bidx + tid
    }

    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Sync]
    }

    open spec fn csyncs(&self, c: Cluster) -> nat {
        1
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for NoFinalBarrier {
    // after the first cluster barrier: cell `tid` of the `answer` of every block of the cluster
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        cp == 1 && buf == self.answer.id() && i == tid
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for NoFinalBarrier {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        let x = self.input.read(32 * b + t, th);
        self.answer.write(t, x.wrapping_mul(2).wrapping_add(1), th);
        th.cluster_sync();
        let n = th.cluster_dim();
        let mut acc: u32 = 0;
        let mut r: u32 = 0;
        while r < n
            invariant
                r <= n,
                th@ == (State { cphase: 1, cpc: 1, ..old(th)@ }),
            decreases n - r,
        {
            acc = acc.wrapping_add(self.answer.read_remote(r, t, th)); //~ ERROR[dsm-exited]
            r += 1;
        }
        self.out.write(32 * b + t, acc, th);
    }
}

} // verus!
