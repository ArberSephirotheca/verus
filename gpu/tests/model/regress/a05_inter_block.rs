// A05  AUDIT COUNTEREXAMPLE: the two-thread obligation `race_free` ranges over two threads of
//      ONE block (same Launch, t1,t2 < l.bdim). Nothing relates two blocks of the same grid.
//
//   __global__ void k(int *out) { out[threadIdx.x] = blockIdx.x; }     // launched <<<2, 32>>>
//
// Thread t of block 0 and thread t of block 1 both write out[t]: an inter-block race on
// global memory. The library accepts the kernel and both launches.
// PORT of redteam-audit/a05_inter_block.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch (ONE grid launch of two blocks instead of two `launch_block` calls; that needs
// `impl GridProtocol`, written here with the empty proof), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Grid2 {
    pub out: Buf,
}

impl Protocol for Grid2 {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Grid2 {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for Grid2 {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let b = th.block_idx();
        self.out.write(tid, b, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Grid2 { out };
    // the two blocks of one <<<2, 32>>> launch
    launch_grid(&mut dev, &k, 2, 32);
}

} // verus!
