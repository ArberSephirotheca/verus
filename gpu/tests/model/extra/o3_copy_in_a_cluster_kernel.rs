// O3  a kernel with a cluster barrier issues an asynchronous copy
//     -> rejected [async-cluster]
//
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   cp_async_wait<0>();
//   cluster.sync();
//
// The rule for asynchronous copies is stated for kernels without cluster barriers, like the
// rule for values that it rests on.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub s: Buf,  // __shared__ unsigned s[32]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.s.len() == 32 && self.s.shared()
        &&& 32 <= self.x.len() && !self.x.shared()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && buf == self.s.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && buf == self.x.id() && i == tid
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
        let tid = th.thread_idx();
        let v = self.s.cp_async(tid, &self.x, tid, th); //~ ERROR[async-cluster]
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.cluster_sync();
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(32);
    let s = dev.alloc_shared(32);
    let k = K { x, s };
    launch_cluster(&mut dev, &k, 4, 2, 32);
}

} // verus!
