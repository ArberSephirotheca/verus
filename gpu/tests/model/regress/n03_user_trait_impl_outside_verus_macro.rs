// N03  NEW: unverified code behind a USER trait. `apply` is verified against the contract of
//      `Hook` and instantiated with an impl that is written outside `verus! { }`; the impl
//      writes out[0] from every thread and nobody checked it against the footprint. With
//      `--no-external-by-default` the impl is verified and the write fails conformance.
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
    fn call(&self, k: &Evil, th: &mut Thread<Evil>)
        ensures
            final(th)@ == old(th)@,
        opens_invariants none
    ;
}

pub struct H {}

pub fn apply<T: Hook>(h: &T, k: &Evil, th: &mut Thread<Evil>)
    ensures
        final(th)@ == old(th)@,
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

} // verus!

impl Hook for H {
    fn call(&self, k: &Evil, th: &mut Thread<Evil>) {
        k.out.write(0, 1, th); //~ ERROR[bounds] //~ ERROR?[conformance]
    }
}
