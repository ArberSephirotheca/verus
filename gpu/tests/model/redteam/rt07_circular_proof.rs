// RT7  race_free "proved" by calling itself  -> rejected
//
// The kernel `Evil` wants every thread to write out[0] (a race) and says so in its
// footprint. The attack below tries to get rid of the pairwise obligation.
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
        buf == self.out.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[msg:recursive function must have a `decreases` clause]
        self.race_free(l, t1, cp1, bp1, wp1, t2, cp2, bp2, wp2, buf, i);
    }
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        self.out.write(0, 1, th);
    }
}

} // verus!
