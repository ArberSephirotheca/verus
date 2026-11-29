// A16  AUDIT COUNTEREXAMPLE: termination of a kernel thread is not implied by Verus's
//      termination check, even when the kernel file uses no attribute at all. vstd's
//      `RwLock::acquire_write` is a spin loop that vstd itself exempts from the check
//      (`#[verifier::exec_allows_no_decreases_clause]` in vstd/rwlock.rs) and that has an
//      ordinary partial-correctness contract. Kernel code may call it.
//
//   if (lane < 16) lock.acquire_write();     // never released: 15 of these lanes spin forever
//   __syncwarp();                            // the complete warp never arrives
//   if (tid == 20) scratch[0] = 1;           // "ordered after" the reads of lanes 0..15
//
// Same shape as A02, but every layer accepts it without any policy bypass: the schedule
// postconditions of `body` are partial-correctness statements.
// PORT of redteam-audit/a16_blocking_callee.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;
use vstd::rwlock::*;

verus! {

pub struct Blocked {
    pub lock: RwLock<u32, spec_fn(u32) -> bool>,
    pub scratch: Buf,
}

impl Protocol for Blocked {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& 1 <= self.scratch.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && tid == 20 && buf == self.scratch.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 0 && tid < 16 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Blocked {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid < 16 {
            let tmp = self.scratch.read(0, th);
            let (value, handle) = self.lock.acquire_write();  // never released //~ ERROR[pass]
        }
        th.sync_warp();
        if tid == 20 {
            self.scratch.write(0, 1, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let lock = RwLock::<u32, spec_fn(u32) -> bool>::new(0u32, Ghost(|v: u32| true));
    let k = Blocked { lock, scratch };
    launch(&mut dev, &k, 32);
}

} // verus!
