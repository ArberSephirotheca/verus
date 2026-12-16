// QN12 a kernel whose first thread waits alone at a barrier, and calls the runtime's function for
//      it, which has no role that the participation pass would see.
//      -> rejected: the runtime is outside of what Verus lets a program call.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Alone {
}

impl Protocol for Alone {
    open spec fn pre(&self, l: Launch) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Alone {
    fn body(&self, th: &mut Thread<Self>) {
        if th.thread_idx() == 0 {
            crate::gpu::rt::sync_threads();  //~ ERROR[msg:cannot use function `kcrate::gpu::rt::sync_threads`]
        }
    }
}

} // verus!
