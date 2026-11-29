// A06  AUDIT COUNTEREXAMPLE: `launch_block<K: Kernel>(k: &K, ..)` shares `&K` between all
//      threads of the block but has no `K: Sync` bound. A kernel struct may therefore contain
//      single-threaded interior mutability. `vstd::cell::InvCell` is such a cell (it holds a
//      `LocalInvariant`, which is `!Sync`): Verus and rustc consider it safe because a `!Sync`
//      value can never be reached from two threads. The trusted launch rule breaks that.
//
//   __global__ void k(int *out) { hidden = threadIdx.x; out[threadIdx.x] = hidden; }
//
// Every thread writes and reads the same cell `hidden` without any ordering. The cell is not
// a `Buf`, so no footprint, no conformance check and no race_free obligation mentions it.
// PORT of redteam-audit/a06_kernel_not_sync.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;
use vstd::cell::InvCell;

verus! {

pub struct Hidden {
    pub cell: InvCell<u32>,
    pub out: Buf,
}

impl Protocol for Hidden {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= self.out.len()
        &&& forall|v: u32| self.cell.inv(v)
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

impl Kernel for Hidden {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let previous = self.cell.replace(tid);  // unordered write by every thread
        let v = self.cell.get();  // unordered read by every thread
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let cell = InvCell::new(0u32, Ghost(|v: u32| true));
    let k = Hidden { cell, out };
    launch(&mut dev, &k, 32); //~ ERROR[msg:cannot be shared between threads safely]
}

} // verus!
