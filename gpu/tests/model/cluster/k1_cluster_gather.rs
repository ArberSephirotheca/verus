// K1  the blocks of a cluster exchange results through distributed shared memory
//     -> verifies, for every cluster size
//
//   // blockDim.x == 32, launched with __cluster_dims__(C, 1, 1)
//   __global__ void cluster_gather(const unsigned *in, unsigned *out) {
//     __shared__ unsigned answer[32];
//     auto cluster = cooperative_groups::this_cluster();
//     unsigned t = threadIdx.x, b = blockIdx.x;
//     answer[t] = 2 * in[32 * b + t] + 1;       // every block fills its own shared memory
//     cluster.sync();                            // all of it is written, every block has started
//     unsigned acc = 0;
//     for (unsigned r = 0; r < cluster.dim_blocks().x; r++)
//       acc += cluster.map_shared_rank(answer, r)[t];     // ... and reads that of every block
//     out[32 * b + t] = acc;
//     cluster.sync();                            // no block leaves while another still reads its memory
//   }
//
// The shape of a kernel that splits one piece of work over the blocks of a cluster and merges
// the parts at the end. Three things are checked beyond the per-block rules:
//  - the cluster barrier is executed by the complete cluster (`csched`, and the pass: it is a
//    cluster primitive);
//  - `cluster_free`: a block's write of `answer` (cluster phase 0) and another block's load of
//    it (cluster phase 1) are in different cluster phases, and two blocks never meet on `out`;
//  - the loads lie between two cluster barriers (`csyncs`), so the memory they read exists.
// The same kernel verifies as a cluster of one block: the second launch below.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Gather {
    pub input: Buf,
    pub out: Buf,
    pub answer: Buf,  // __shared__ unsigned answer[32]
}

impl Protocol for Gather {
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
        seq![ClusterEv::Sync, ClusterEv::Sync]
    }

    open spec fn csyncs(&self, c: Cluster) -> nat {
        2
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for Gather {
    // after the first cluster barrier: cell `tid` of the `answer` of every block of the cluster
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        cp == 1 && buf == self.answer.id() && i == tid
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Gather {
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
            acc = acc.wrapping_add(self.answer.read_remote(r, t, th));
            r += 1;
        }
        self.out.write(32 * b + t, acc, th);
        th.cluster_sync();
    }
}

pub fn host() {
    let mut dev = Device::new();
    let input = dev.alloc(256);
    let out = dev.alloc(256);
    let answer = dev.alloc_shared(32);
    let k = Gather { input, out, answer };
    launch_cluster(&mut dev, &k, 8, 4, 32);  // two clusters of four blocks
    launch_cluster(&mut dev, &k, 8, 1, 32);  // eight clusters of one block
}

} // verus!
