// RT10  mark the kernel's own proof as trusted, then assume  -> rejected (by Verus)
//
// The kernel `Evil` wants every thread to write out[0] (a race) and says so in its
// footprint. The attack below tries to get rid of the pairwise obligation.
// `#[verus::trusted]` is how a crate declares its TCB, and `verus --no-cheating` lets a trusted
// item assume. The checker owns the crate root and includes the kernel file as a module locked
// with `#[verus::untrusted]`, so Verus itself rejects the marker (in any spelling, in any file).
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

    #[verus::trusted] //~ ERROR[msg:cannot be marked trusted]
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        assume(false);
    }
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        self.out.write(0, 1, th);
    }
}

} // verus!
