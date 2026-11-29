// K6n-raw  the kernel of K6n with its condition declared block-uniform  -> rejected, by the pass
//
//   if (cluster.block_rank() == 0) cluster.sync();
//
// `rank == 0` is the same in every thread of a block, so `uniform_block` accepts it (the block
// schedule may depend on the block). That is enough for `__syncthreads()` and not for the
// cluster barrier: the participation pass of Verus keeps the three levels apart and rejects a
// cluster primitive under a condition that is only block-uniform. Nothing reaches the solver.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct OneBlockSyncsRaw {}

impl Protocol for OneBlockSyncsRaw {
    open spec fn pre(&self, l: Launch) -> bool {
        l.cdim == 2
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Sync]
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Guard(l.rank() == 0)]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for OneBlockSyncsRaw {
    fn body(&self, th: &mut Thread<Self>) {
        let rank = th.cluster_rank();
        if th.uniform_block(rank == 0) {
            th.cluster_sync(); //~ ERROR[pass]
        }
    }
}

} // verus!
