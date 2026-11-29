// N02  NEW: no attribute at all. The `impl Kernel` is simply written OUTSIDE `verus! { }`.
//      By default Verus ignores such items, so the racy body was never verified and the
//      original checker accepted the kernel. The checker now runs Verus with
//      `--no-external-by-default`: the impl is verified like any other and fails conformance.
//
//   __global__ void k(int *out) { out[0] = 1; }      // every thread writes out[0]
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

impl Protocol for Evil {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    // a race-free footprint that the body does not respect
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Evil { out };
    launch(&mut dev, &k, 32);
}

} // verus!

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        self.out.write(0, 1, th); //~ ERROR[conformance]
    }
}
