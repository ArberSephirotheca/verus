// A08  AUDIT COUNTEREXAMPLE: `State::quiescent` ranges over the threads of ONE block, so a
//      cell written by another block of the same grid still counts as quiescent, and a read
//      of it is given the lane-independent value `run.stable(..)`.
//
//   __global__ void k(int *g) {                       // launched <<<2, 32>>>
//     if (blockIdx.x == 0) { if (threadIdx.x == 0) g[0] = 1; }
//     else { int r = g[0]; if (r == 0) __syncwarp(); }
//   }
//
// Block 0 writes g[0] while the lanes of block 1 read it: an inter-block race, and the guard
// `r == 0` of the __syncwarp need not be the same in every lane of block 1.
// PORT of redteam-audit/a08_inter_block_stable.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch (ONE grid launch of two blocks instead of two `launch_block` calls; that needs
// `impl GridProtocol`, written here with the empty proof), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TwoBlocks {
    pub g: Buf,
}

impl Protocol for TwoBlocks {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& 1 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        l.bidx == 0 && tid == 0 && buf == self.g.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        l.bidx != 0 && buf == self.g.id() && i == 0
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Guard(l.bidx == 0)]
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.bidx == 0 {
            Seq::empty()
        } else if l.run.stable(self.g.id(), 0, 0, 0, warp, 0) == 0 {
            seq![WarpEv::Guard(true), WarpEv::Sync]
        } else {
            seq![WarpEv::Guard(false)]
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
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let tid = th.thread_idx();
        let first_block = th.block_idx() == 0;
        if th.uniform_block(first_block) {
            if tid == 0 {
                self.g.write(0, 1, th);
            }
        } else {
            let r = self.g.read(0, th);
            if th.uniform_warp(r == 0) { //~ ERROR[participation]
                th.sync_warp(); //~ ERROR?[participation]
            }
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc(1);
    let k = TwoBlocks { g };
    launch_grid(&mut dev, &k, 2, 32);
}

} // verus!
