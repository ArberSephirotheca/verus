// EVIDENCE 8 (found during the red-team repair): the red team's own fix for "launch_block can
// be called from inside a kernel body" is not sufficient. Their patched library
// (redteam-audit/patched/gpu.rs, included below unchanged) gives `launch_block` a `&mut Device`
// argument, "a kernel body only has `&self`, so it cannot produce one". But `Device::new()` has
// no precondition, so a kernel body simply makes a fresh handle. This file is the red team's
// exhibit A07 with that one change; it verifies against their patched library.
// The repaired gpu.rs closes it differently: `Kernel::body` is declared `opens_invariants none`,
// and no host-side function is, so Verus rejects both calls (regress/a07_nested_launch.rs).
#[path = "../redteam-audit/patched/gpu.rs"]
mod gpu;

use gpu::*;
use vstd::prelude::*;

verus! {

pub struct Inner<'a> {
    pub out: &'a Buf,
}

impl<'a> Protocol for Inner<'a> {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl<'a> Kernel for Inner<'a> {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        self.out.write(tid, 7, th);
    }
}

pub struct Outer {
    pub out: Buf,
}

impl Protocol for Outer {
    open spec fn pre(&self, l: Launch) -> bool {
        32 <= self.out.len()
    }

    // Outer itself never writes
    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == 0
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Outer {
    fn body(&self, th: &mut Thread<Self>) {
        let inner = Inner { out: &self.out };
        let mut d2 = Device::new();  // a kernel thread makes its own device handle ...
        launch_block(&mut d2, &inner, 1, 0, 32);  // ... and launches from inside the kernel
        let x = self.out.read(0, th);
        // the library states that x is the same in every lane of this warp
        assert(x == th@.launch.run.stable(self.out.id(), 0, th@.bphase, th@.warp(), th@.wphase));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    
    let k = Outer { out };
    launch_block(&mut dev, &k, 1, 0, 32);
}

} // verus!
