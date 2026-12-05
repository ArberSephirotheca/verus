// A12  AUDIT PROBE (what this checks and an unbounded-integer encoding does not):
//
//   __global__ void k(int *out) { out[threadIdx.x * 0x10000000u] = 1; }   // 32 threads
//
// Over the mathematical integers the indices tid * 2^28 are pairwise distinct. In 32-bit
// arithmetic thread 0 and thread 16 both write out[0]. Verus forces the kernel author to
// say which is meant: plain `*` must be proved not to overflow (first function: rejected),
// and with `wrapping_mul` the footprint is the wrapped value and race_free fails.
// PORT of redteam-audit/a12_machine_integers.rs (a completeness probe, not an attack): header and launch call only.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Wrap {
    pub out: Buf,
}

impl Protocol for Wrap {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.out.len() == 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == (tid * 0x1000_0000) % 0x1_0000_0000
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Wrap {
    fn unchecked_index<K: Protocol>(th: &Thread<K>) -> u32
        requires
            th@.tid < 32,
    {
        let tid = th.thread_idx();
        tid * 0x1000_0000 //~ ERROR[msg:possible arithmetic underflow/overflow]
    }
}

impl Kernel for Wrap {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let i = tid.wrapping_mul(0x1000_0000);
        self.out.write(i, 1, th);
    }
}

} // verus!
