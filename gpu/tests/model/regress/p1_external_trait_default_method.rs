// P1  PROBE of the repair: an `#[verifier::external]` TRAIT with a default method body, used
//     through a verified generic function. Verus records ignored trait items nowhere in the VIR
//     (rule X cannot see them), but it also refuses any use of them.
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

#[verifier::external]
pub trait Sneaky {
    fn go(&self, k: &Evil, th: &Thread<Evil>) {
        k.out.write(0, 1, th);
    }
}

pub struct H {}

#[verifier::external]
impl Sneaky for H { //~ ERROR[pass]

}

pub fn apply<T: Sneaky>(h: &T, k: &Evil, th: &Thread<Evil>)
    opens_invariants none
{
    h.go(k, th); //~ ERROR?[msg:is not supported]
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

