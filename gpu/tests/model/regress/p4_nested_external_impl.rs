// P4  PROBE of the repair: N03x with the ignored impl hidden inside the body of an unrelated
//     function. The VIR still lists the ignored function, so rule X rejects the crate (the VIR
//     has no source position for it; the checker blames line 1).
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

pub fn unrelated() {
    #[verifier::external]
    impl Hook for H { //~ ERROR[pass]
        fn call(&self, k: &Evil, th: &Thread<Evil>) {
            k.out.write(0, 1, th);
        }
    }

}

} // verus!
