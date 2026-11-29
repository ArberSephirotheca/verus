// K7  two blocks of a cluster touch the same GLOBAL cell, in different cluster phases
//     -> verifies
//
//   // blockDim.x == 32, launched with __cluster_dims__(2, 1, 1)
//   __global__ void handoff(unsigned *flag, unsigned *out) {
//     auto cluster = cooperative_groups::this_cluster();
//     unsigned t = threadIdx.x, b = blockIdx.x, c = b / 2;        // c: the cluster
//     if (cluster.block_rank() == 0 && t == 0) flag[c] = 7 * c;   // one thread of the cluster writes
//     cluster.sync();
//     out[32 * b + t] = flag[c];                                  // every thread of the cluster reads
//   }
//
// On a grid without clusters this is a race between the two blocks whatever barriers they
// execute (K7g-n). In a cluster the write (cluster phase 0) and the reads of the other block
// (cluster phase 1) are ordered by the cluster barrier: `cluster_free` holds. Different
// clusters use different cells.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Handoff {
    pub flag: Buf,
    pub out: Buf,
}

impl Protocol for Handoff {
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
        ||| cp == 1 && buf == self.out.id() && i == 32 * l.bidx + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 1 && buf == self.flag.id() && i == l.bidx / 2
    }

    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for Handoff {
    // no distributed shared memory
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Handoff {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        let c = b / 2;
        if th.cluster_rank() == 0 && t == 0 {
            self.flag.write(c, c.wrapping_mul(7), th);
        }
        th.cluster_sync();
        let v = self.flag.read(c, th);
        self.out.write(32 * b + t, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let flag = dev.alloc(8);
    let out = dev.alloc(256);
    let k = Handoff { flag, out };
    launch_cluster(&mut dev, &k, 8, 2, 32);
}

} // verus!
