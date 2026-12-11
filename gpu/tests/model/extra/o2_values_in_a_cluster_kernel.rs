// O2  a kernel with a cluster barrier asks what a block phase that is over has left
//     -> rejected [values-cluster]
//
//   __syncthreads();
//   // ... a proof step about the memory after block phase 0 ...
//   cluster.sync();
//
// The rule for values is stated for kernels without cluster barriers: a block phase is
// counted within a cluster phase, and the rule does not say which.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        true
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

    open spec fn csyncs(&self, c: Cluster) -> nat {
        1
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for K {
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        th.sync_threads();
        th.left_phase(Ghost(0), Ghost(0), Ghost(0)); //~ ERROR[values-cluster]
        th.cluster_sync();
    }
}

pub fn host() {
    let mut dev = Device::new();
    let k = K {  };
    launch_cluster(&mut dev, &k, 4, 2, 32);
}

} // verus!
