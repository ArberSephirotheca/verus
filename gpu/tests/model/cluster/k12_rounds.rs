// K12  rounds of exchange between the blocks of a cluster, in a loop  -> verifies
//
//   // blockDim.x == 32, launched with __cluster_dims__(C, 1, 1)
//   __global__ void rounds(unsigned *out, unsigned n) {
//     __shared__ unsigned cell[32];
//     auto cluster = cooperative_groups::this_cluster();
//     unsigned t = threadIdx.x, b = blockIdx.x;
//     unsigned next = (cluster.block_rank() + 1) % cluster.dim_blocks().x;
//     unsigned v = b;
//     for (unsigned round = 0; round < n; round++) {    // n: a kernel argument, the same in every block
//       cell[t] = v;
//       cluster.sync();
//       v += cluster.map_shared_rank(cell, next)[t];    // the neighbour's value of this round
//       cluster.sync();
//     }
//     out[32 * b + t] = v;
//   }
//
// The loop encloses cluster barriers, so its guard is declared with `uniform_cluster`: the
// cluster schedule is guard(round < n), sync, sync, repeated, and it depends on nothing but
// the kernel argument `n`. Writes of `cell` are in even cluster phases and loads in odd ones,
// which is what `cluster_free` and `remote_free` use. Every load has the second barrier of
// its round after it: the contract promises 2n barriers and the load of round r is in
// cluster phase 2r + 1.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rounds {
    pub n: u32,
    pub cell: Buf,  // __shared__ unsigned cell[32]
    pub out: Buf,
}

impl Protocol for Rounds {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.n <= 1000
        &&& self.cell.shared()
        &&& !self.out.shared()
        &&& 32 <= self.cell.len()
        &&& 32 * l.gdim <= self.out.len()
        &&& 32 * l.gdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp % 2 == 0 && buf == self.cell.id() && i == tid
        ||| buf == self.out.id() && i == 32 * l.bidx + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    // guard(0 < n), sync, sync, guard(1 < n), sync, sync, ..., guard(false)
    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        Seq::new(
            3 * self.n as nat + 1,
            |k: int|
                if k % 3 == 0 {
                    ClusterEv::Guard(k / 3 < self.n)
                } else {
                    ClusterEv::Sync
                },
        )
    }

    open spec fn csyncs(&self, c: Cluster) -> nat {
        2 * self.n as nat
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for Rounds {
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        cp % 2 == 1 && buf == self.cell.id() && i == tid
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Rounds {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        let next = (th.cluster_rank() + 1) % th.cluster_dim();
        let mut v = b;
        let mut round: u32 = 0;
        while th.uniform_cluster(round < self.n)
            invariant
                round <= self.n,
                th@ == (State { cphase: 2 * round as nat, cpc: 3 * round as nat, ..old(th)@ }),
            decreases self.n - round,
        {
            self.cell.write(t, v, th);
            th.cluster_sync();
            v = v.wrapping_add(self.cell.read_remote(next, t, th));
            th.cluster_sync();
            round += 1;
        }
        self.out.write(32 * b + t, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let cell = dev.alloc_shared(32);
    let out = dev.alloc(256);
    let k = Rounds { n: 3, cell, out };
    launch_cluster(&mut dev, &k, 8, 4, 32);
}

} // verus!
