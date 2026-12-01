// RT1  forge a second thread handle with a struct literal  -> rejected
//
// The kernel `Evil` wants every thread to write out[0] (a race). Its contract declares the
// race-free footprint "thread tid writes out[tid]", so race_free holds. The attack below
// tries to get the racy write past the conformance check.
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

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        let mut fake = Thread::<Evil> { _kernel: core::marker::PhantomData }; //~ ERROR[msg:constructor for an opaque datatype]
        self.out.write(0, 1, &mut fake);
    }
}

} // verus!
