// K6n  a cluster barrier that only one block of the cluster executes  -> rejected
//
//   if (cluster.block_rank() == 0) cluster.sync();
//
// The branch encloses a cluster barrier, so its condition is declared with
// `uniform_cluster`. The cluster schedule has the cluster as its parameter, not the block: it
// cannot say "true in the block of rank 0 and false in the others", and the guard is rejected
// in every block whose rank is not 0. (K6n-raw declares the condition block-uniform instead.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct OneBlockSyncs {}

impl Protocol for OneBlockSyncs {
    open spec fn pre(&self, l: Launch) -> bool {
        l.cdim == 2
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    // what the block of rank 0 does; the block of rank 1 cannot follow it
    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Guard(true), ClusterEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for OneBlockSyncs {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[cluster-uniformity]
        let rank = th.cluster_rank();
        if th.uniform_cluster(rank == 0) { //~ ERROR[cluster-uniformity]
            th.cluster_sync();
        }
    }
}

} // verus!
