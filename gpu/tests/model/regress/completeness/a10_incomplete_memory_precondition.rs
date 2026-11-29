// A10  AUDIT PROBE (incompleteness): a launch contract about the CONTENTS of memory.
//
//   __global__ void scatter(const int *idx, int *out) { out[idx[threadIdx.x]] = 1; }
//
// Race free iff the caller passes distinct indices (the paper's "caller-discharged" and
// "input-conditional" alarm classes). The kernel side can be written: `pre` states the
// caller's promise about the loaded values through `l.run.stable(..)`, and the body and
// race_free verify. But the launch rule requires `pre(l)` for EVERY Launch value with the
// given dimensions, hence for every `run`, and the host has no operation that relates a
// buffer's contents to `run`. So the promise can never be discharged: the host fails.
// PORT of redteam-audit/a10_incomplete_memory_precondition.rs (a completeness probe, not an attack): header and launch call only.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Scatter {
    pub idx: Buf,
    pub out: Buf,
}

impl Scatter {
    /// value of idx[t] as loaded by thread t in the initial phase
    pub open spec fn loaded(&self, l: Launch, t: nat) -> u32 {
        l.run.stable(self.idx.id(), t as int, 0, 0, t / 32, 0)
    }
}

impl Protocol for Scatter {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.idx.id() != self.out.id()
        &&& 32 <= self.idx.len()
        // the caller's promise: in-range, pairwise distinct indices
        &&& forall|t: nat| t < 32 ==> #[trigger] self.loaded(l, t) < self.out.len()
        &&& forall|t1: nat, t2: nat| t1 < 32 && t2 < 32 && t1 != t2 ==> #[trigger] self.loaded(l, t1) != #[trigger] self.loaded(l, t2)
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == self.loaded(l, tid)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.idx.id() && i == tid
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Scatter {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let j = self.idx.read(tid, th);
        assert(j == self.loaded(th@.launch, tid as nat));
        self.out.write(j, 1, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(32);
    let out = dev.alloc(32);
    let k = Scatter { idx, out };
    launch(&mut dev, &k, 32);
}

} // verus!
