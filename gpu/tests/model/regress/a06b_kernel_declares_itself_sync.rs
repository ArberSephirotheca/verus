// A06b  PROBE of the repair (follow-up to the red team's A06): the kernel object holds the
//       single-threaded cell and DECLARES ITSELF `Sync` with an `unsafe impl`, marked
//       `#[verifier::external]` as Verus requires. The impl has no function, so the VIR does not
//       list it (rule X cannot see it). rustc rejects it: the checker's crate root puts
//       `#[forbid(unsafe_code)]` on the kernel module. Had it passed, Verus would still reject
//       the two cell operations in the body (device code), which this probe does not reach.
use crate::gpu::*;
use vstd::prelude::*;
use vstd::cell::InvCell;

verus! {

pub struct Hidden {
    pub cell: InvCell<u32>,
    pub out: Buf,
}

#[verifier::external]
unsafe impl Sync for Hidden { //~ ERROR[msg:implementation of an `unsafe` trait] //~ ERROR[pass]

}

impl Protocol for Hidden {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= self.out.len()
        &&& forall|v: u32| self.cell.inv(v)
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

impl Kernel for Hidden {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let previous = self.cell.replace(tid);  // unordered write by every thread
        let v = self.cell.get();  // unordered read by every thread
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let cell = InvCell::new(0u32, Ghost(|v: u32| true));
    let k = Hidden { cell, out };
    launch(&mut dev, &k, 32);
}

} // verus!
