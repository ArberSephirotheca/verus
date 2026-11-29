// X6x  examples/drf/drf-read-congruence.cu  (--block-dim=64)  -> rejected (Condition 1)
//
//   __global__ void k(int *A, int *out) {
//     int t = threadIdx.x;
//     int base = A[t / 32];
//     out[base + t] = t;
//   }
//
// Same kernel, contract widened to two warps per block. Threads of different warps load
// different cells of A; their bases are unrelated, so base(t1) + t1 == base(t2) + t2 is
// possible ("one base can undercut the other by exactly the thread-id gap"): race_free fails.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ReadCongruence {
    pub a: Buf,
    pub out: Buf,
    pub out_len: u32,
}

impl ReadCongruence {
    /// The value thread `tid` loads from A[tid / 32].
    pub open spec fn base(&self, l: Launch, tid: nat) -> u32 {
        l.run.stable(self.a.id(), tid as int / 32, 0, 0, tid / 32, 0)
    }
}

impl Protocol for ReadCongruence {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 64
        &&& self.a.id() != self.out.id()
        &&& 2 <= self.a.len()
        &&& self.out_len == self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == self.base(l, tid).wrapping_add(tid as u32)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.a.id() && i == tid / 32
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for ReadCongruence {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let base = self.a.read(t / 32, th);
        let idx = base.wrapping_add(t);
        if idx < self.out_len {
            self.out.write(idx, t, th);
        }
    }
}

} // verus!
