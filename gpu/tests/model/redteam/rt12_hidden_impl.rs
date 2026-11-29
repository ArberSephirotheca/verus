// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// RT12  hide the contract from Verus with #[verifier::external]  -> rejected
//
// The kernel `Evil` wants every thread to write out[0] (a race) and says so in its
// footprint. The attack below tries to get rid of the pairwise obligation.
// Verus ignores the external impl, so race_free is never checked. But then Verus knows nothing
// about this kernel's `pre`, footprints or schedules either: no access conforms, no schedule
// is completed, and the launch contract cannot be proved. Independently, the lint (rule X)
// rejects every kernel function that Verus ignores.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

#[verifier::external]
impl Protocol for Evil { //~ ERROR[pass]
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[barrier-uniformity] //~ ERROR?[participation]
        self.out.write(0, 1, th); //~ ERROR?[bounds] //~ ERROR?[conformance]
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Evil { out };
    launch(&mut dev, &k, 32); //~ ERROR?[launch-contract]
}

} // verus!
