// K7g-n  the kernel of K7 launched WITHOUT cluster dimensions  -> rejected, for a race between blocks
//
//   __global__ void handoff(unsigned *flag, unsigned *out) {    // launched <<<8, 32>>>, no __cluster_dims__
//     unsigned t = threadIdx.x, b = blockIdx.x, c = b / 2;
//     if (b % 2 == 0 && t == 0) flag[c] = 7 * c;
//     cooperative_groups::this_cluster().sync();                // the cluster is the block itself
//     out[32 * b + t] = flag[c];
//   }
//
// The same code as K7. Without cluster dimensions every block is a cluster of its own: the
// barrier orders the threads of one block (`race_free` holds, as in K2) and says nothing
// about blocks 2c and 2c + 1, which meet on flag[c]. A grid launch asks for `GridProtocol`,
// whose obligation has no phase to appeal to.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct HandoffGrid {
    pub flag: Buf,
    pub out: Buf,
}

impl Protocol for HandoffGrid {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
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

impl GridProtocol for HandoffGrid {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for HandoffGrid {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let b = th.block_idx();
        let c = b / 2;
        if b % 2 == 0 && t == 0 {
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
    let k = HandoffGrid { flag, out };
    launch_grid(&mut dev, &k, 8, 32);
}

} // verus!
