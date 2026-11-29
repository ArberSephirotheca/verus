// X6  examples/drf/drf-read-congruence.cu  (--block-dim=32)  -> verifies
//
//   __global__ void k(int *A, int *out) {
//     int t = threadIdx.x;
//     int base = A[t / 32];
//     out[base + t] = t;
//   }
//
// A DATA-DEPENDENT footprint: the cell a thread writes depends on a value it loads. A is
// never written, so the loaded value is the phase-stable value run.stable(A, t/32, ..), and
// the footprint is stated with it. With one warp per block both threads of a pair load the
// same cell, hence the same base, and their indices differ by the thread id.
// (Rust safety needs a bounds check before the store; the CUDA original has none.)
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
        &&& l.bdim == 32
        &&& self.a.id() != self.out.id()
        &&& 1 <= self.a.len()
        &&& self.out_len == self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == self.base(l, tid).wrapping_add(tid as u32)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.a.id() && i == tid / 32
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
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

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(4);
    let out = dev.alloc(4096);
    let k = ReadCongruence { a, out, out_len: 4096 };
    launch(&mut dev, &k, 32);
}

} // verus!
