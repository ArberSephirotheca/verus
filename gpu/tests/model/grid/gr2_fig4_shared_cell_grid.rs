// GR2  Figure 4 (S4) with the cell in a `__shared__` array, on a grid of three blocks
//      -> verifies
//
// S4 needs the launch fact gridDim.x == 1: its cell g[0] is global, and a second block would
// write it while this block reads it. Here every block has its own g, so the read is stable
// on any grid: `quiescent` asks about other blocks only for global buffers.
//
// S4  WarpDRF paper Figure 4: the guard of a warp primitive depends on a value read from
//     shared memory, yet is uniform in the reference execution
//
//   Initial: g[0] = 0;
//   1 int r = g[0];
//   2 if (r == 0) {
//   3     warp_sync();
//   4     if (tid == 0)
//   5         g[0] = 1;
//   6 }
//
// Every thread reads g[0] in warp phase 0 and the only write to g[0] is in warp phase 1, so
// all lanes read the same value. The library states this as a fact about the reference
// execution: a read of a location that no thread may write concurrently returns
// `run.stable(..)`, a value with no lane parameter. The warp schedule is phrased in terms of
// that value, so it covers both inputs (g[0] == 0 and g[0] != 0) and no initial-memory
// precondition is needed.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Fig4 {
    pub g: Buf,
}

impl Protocol for Fig4 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.g.shared()  // __shared__ int g[1]
        &&& l.bdim <= 32  // the block is one (complete) warp
        &&& 1 <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.g.id() && i == 0 && tid == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 0 && buf == self.g.id() && i == 0
    }

    // the guard is `g[0] == 0`, evaluated on the value g[0] has during warp phase 0
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.run.stable(self.g.id(), 0, 0, 0, warp, 0) == 0 {
            seq![WarpEv::Guard(true), WarpEv::Sync]
        } else {
            seq![WarpEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Fig4 {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Fig4 {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let r = self.g.read(0, th);
        // nobody may write g[0] while this warp is in phase (0, 0), so r == run.stable(g, 0, ..)
        if th.uniform_warp(r == 0) {
            th.sync_warp();
            if tid == 0 {
                self.g.write(0, 1, th);
            }
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc_shared(1);
    let k = Fig4 { g };
    launch_grid(&mut dev, &k, 3, 2);  // three blocks; in each, threads 0 and 1 form the complete warp
}

} // verus!
