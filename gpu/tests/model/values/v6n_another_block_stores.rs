// V6n  a block-level value claimed for a global cell that another block stores  -> rejected
//
//   __global__ void k(int *g) {                       // launched <<<2, 64>>>
//     if (blockIdx.x == 0) { if (threadIdx.x == 0) g[0] = 1; }
//     else { int r = g[0]; if (r == 0) __syncthreads(); }
//   }
//
// A08 one level up: block 0 stores g[0] while the threads of block 1 load it, an inter-block
// race, and the guard `r == 0` of the barrier need not be the same in every thread of block
// 1. `block_quiescent` asks about every block for a global cell, so the load is not given
// the block-level value, and the two-block obligation fails as well.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TwoBlocks {
    pub g: Buf,
}

impl Protocol for TwoBlocks {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 64
        &&& 1 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        l.bidx == 0 && tid == 0 && buf == self.g.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        l.bidx != 0 && buf == self.g.id() && i == 0
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        if l.bidx == 0 {
            seq![BlockEv::Guard(true)]
        } else if l.run.block_stable(self.g.id(), 0, 0, 0) == 0 {
            seq![BlockEv::Guard(false), BlockEv::Guard(true), BlockEv::Sync]
        } else {
            seq![BlockEv::Guard(false), BlockEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for TwoBlocks {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for TwoBlocks {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[barrier-uniformity]
        let tid = th.thread_idx();
        let first_block = th.block_idx() == 0;
        if th.uniform_block(first_block) {
            if tid == 0 {
                self.g.write(0, 1, th);
            }
        } else {
            let r = self.g.read(0, th);
            if th.uniform_block(r == 0) { //~ ERROR[barrier-uniformity]
                th.sync_threads(); //~ ERROR?[barrier-uniformity]
            }
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc(1);
    let k = TwoBlocks { g };
    launch_grid(&mut dev, &k, 2, 64);
}

} // verus!
