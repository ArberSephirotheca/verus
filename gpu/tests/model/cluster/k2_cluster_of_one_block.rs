// K2  the cluster barrier in a launch without cluster dimensions  -> verifies
//
//   __global__ void rotate(unsigned *out) {          // blockDim.x == 64, no __cluster_dims__
//     __shared__ unsigned s[64];
//     unsigned t = threadIdx.x;
//     s[t] = 3 * t;
//     cooperative_groups::this_cluster().sync();     // the cluster is the block
//     out[t] = s[(t + 1) % 64];
//   }
//
// A launch without cluster dimensions runs every block as a cluster of its own, so the
// cluster barrier orders the threads of the block as `__syncthreads()` would. The write and
// the read of `s` are in cluster phases 0 and 1, and the rule for two threads of one block
// compares cluster phases too. Nothing of `ClusterProtocol` is needed.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub s: Buf,  // __shared__ unsigned s[64]
    pub out: Buf,
}

impl Protocol for Rotate {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 64
        &&& self.s.id() != self.out.id()
        &&& 64 <= self.s.len()
        &&& 64 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && buf == self.s.id() && i == tid
        ||| cp == 1 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 1 && buf == self.s.id()
    }

    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        seq![ClusterEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Rotate {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        self.s.write(t, 3 * t, th);
        th.cluster_sync();
        let v = self.s.read((t + 1) % 64, th);
        self.out.write(t, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let s = dev.alloc_shared(64);
    let out = dev.alloc(64);
    let k = Rotate { s, out };
    launch(&mut dev, &k, 64);
}

} // verus!
