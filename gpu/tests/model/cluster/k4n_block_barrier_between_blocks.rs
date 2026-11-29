// K4n  `__syncthreads()` where K1 has its cluster barrier  -> rejected, for a race between blocks
//
//   cluster.sync();                               // every block has started
//   answer[t] = 2 * in[32 * b + t] + 1;
//   __syncthreads();                              // orders the threads of ONE block
//   for (unsigned r = 0; r < cluster.dim_blocks().x; r++)
//     acc += cluster.map_shared_rank(answer, r)[t];
//   out[32 * b + t] = acc;
//   cluster.sync();
//
// The loads lie between two cluster barriers, so the memory exists, and inside each block the
// block barrier orders the write of `answer` before the loads (`remote_free` holds). But a
// block barrier says nothing about another block: block A's write and block B's load of A's
// `answer` are in the same cluster phase.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct BlockBarrier {
    pub input: Buf,
    pub out: Buf,
    pub answer: Buf,  // __shared__ unsigned answer[32]
}

impl Protocol for BlockBarrier {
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
        ||| cp == 1 && bp == 0 && buf == self.answer.id() && i == tid
        ||| cp == 1 && bp == 1 && buf == self.out.id() && i == 32 * l.bidx + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 1 && bp == 0 && buf == self.input.id() && i == 32 * l.bidx + tid
    }

    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Sync, ClusterEv::Sync]
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn csyncs(&self, c: Cluster) -> nat {
        2
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for BlockBarrier {
    // after the first cluster barrier: cell `tid` of the `answer` of every block of the cluster
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        cp == 1 && bp == 1 && buf == self.answer.id() && i == tid
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[cluster-race-free]
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for BlockBarrier {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        th.cluster_sync();
        let x = self.input.read(32 * b + t, th);
        self.answer.write(t, x.wrapping_mul(2).wrapping_add(1), th);
        th.sync_threads();
        let n = th.cluster_dim();
        let mut acc: u32 = 0;
        let mut r: u32 = 0;
        while r < n
            invariant
                r <= n,
                th@ == (State { cphase: 1, cpc: 1, bphase: 1, bpc: 1, ..old(th)@ }),
            decreases n - r,
        {
            acc = acc.wrapping_add(self.answer.read_remote(r, t, th));
            r += 1;
        }
        self.out.write(32 * b + t, acc, th);
        th.cluster_sync();
    }
}

} // verus!
