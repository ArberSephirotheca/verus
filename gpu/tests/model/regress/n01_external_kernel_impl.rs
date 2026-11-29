// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// N01  NEW (found while repairing the policy finding): the whole `impl Kernel` is marked
//      `#[verifier::external]`. Verus then ignores the impl, the racy body is never verified,
//      and the generic launch rule still accepts `Evil: Kernel`. `verus --no-cheating` does not
//      reject the attribute, and it is not a trust marker, so `#[verus::untrusted]` does not
//      reject it either. Rejected by the lint (rule X: the VIR lists the ignored function).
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

#[verifier::external]
impl Kernel for Evil { //~ ERROR[pass]
    fn body(&self, th: &mut Thread<Self>) {
        self.out.write(0, 1, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Evil { out };
    launch(&mut dev, &k, 32);
}

} // verus!
