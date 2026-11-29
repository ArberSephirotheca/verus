// GR3  a warp primitive guarded by a GLOBAL read-only cell, on a grid of three blocks
//      -> verifies
//
//   __global__ void k(const int *flag, int *out) {            // launched <<<3, 64>>>
//     int r = flag[0];
//     if (r == 0) { __syncwarp(); }
//     out[blockIdx.x * blockDim.x + threadIdx.x] = r;
//   }
//
// flag[0] is global, so `quiescent` asks that no thread of ANY block may write it. Nobody does:
// the read is stable, every lane of every warp of every block sees the same value, and the
// guard is warp-uniform. (The red team's A08 is the same shape with one block writing the cell;
// it is rejected.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct FlagGuard {
    pub flag: Buf,
    pub out: Buf,
}

impl Protocol for FlagGuard {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.flag.id() != self.out.id()
        &&& 1 <= self.flag.len()
        &&& l.bidx * l.bdim + l.bdim <= self.out.len()
        &&& l.bidx * l.bdim + l.bdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 0 && buf == self.flag.id() && i == 0
    }

    // the guard is `flag[0] == 0`, evaluated on the value flag[0] has during warp phase 0
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.run.stable(self.flag.id(), 0, 0, 0, warp, 0) == 0 {
            seq![WarpEv::Guard(true), WarpEv::Sync]
        } else {
            seq![WarpEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for FlagGuard {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for FlagGuard {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let r = self.flag.read(0, th);
        if th.uniform_warp(r == 0) {
            th.sync_warp();
        }
        let i = th.block_idx() * th.block_dim() + tid;
        self.out.write(i, r, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let flag = dev.alloc(1);
    let out = dev.alloc(192);
    let k = FlagGuard { flag, out };
    launch_grid(&mut dev, &k, 3, 64);
}

} // verus!
