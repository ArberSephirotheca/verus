// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// N03x NEW: N03 with the impl marked `#[verifier::external]` explicitly (inside verus!).
//      `--no-external-by-default` does not apply to an explicit attribute and `--no-cheating`
//      does not reject it. Rejected by the lint (rule X). The VIR records an ignored function
//      by path only, without a source position; `fn call` occurs twice in this file, so the
//      checker blames line 1.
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

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

pub trait Hook {
    fn call(&self, k: &Evil, th: &Thread<Evil>)
        opens_invariants none
    ;
}

pub struct H {}

pub fn apply<T: Hook>(h: &T, k: &Evil, th: &Thread<Evil>)
    opens_invariants none
{
    h.call(k, th);
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        let h = H {  };
        apply(&h, self, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Evil { out };
    launch(&mut dev, &k, 32);
}

#[verifier::external]
impl Hook for H { //~ ERROR[pass]
    fn call(&self, k: &Evil, th: &Thread<Evil>) {
        k.out.write(0, 1, th);
    }
}

} // verus!
