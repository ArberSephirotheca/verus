// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// G2  GAP EXHIBIT: iteration skew. Expected verdict: rejected, for participation.
//     Verus + gpu.rs ALONE VERIFY IT; only the lint rejects it.
//
//   int a = tid < 16 ? 2 : 1;
//   int b = tid < 16 ? 2 : 4;
//   for (int i = 0; i < a; ++i)
//     for (int j = 0; j < b; ++j)
//       result[4 * (i * b + j) ... + tid] = warp_count(true);
//
// Every lane executes the reduction exactly a*b = 4 times, so every lane follows the warp
// schedule [Reduce, Reduce, Reduce, Reduce]. But lanes 0..15 are at iterations
// (0,0) (0,1) (1,0) (1,1) and lanes 16..31 at (0,0) (0,1) (0,2) (0,3): the third and fourth
// reductions happen in different dynamic blocks, each with half the warp (this is Figure 5
// of the paper with the trip counts arranged to hide it from a counting argument).
// lint.py (rule D2) rejects the reduction: its enclosing loop guards are undeclared.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Skew {
    pub result: Buf,
}

impl Protocol for Skew {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& 128 <= self.result.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.result.id() && 0 <= i < 128 && i % 32 == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Reduce, WarpEv::Reduce, WarpEv::Reduce, WarpEv::Reduce]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Skew {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let a: u32 = if tid < 16 { 2 } else { 1 };
        let b: u32 = if tid < 16 { 2 } else { 4 };
        let mut i: u32 = 0;
        while i < a
            invariant
                i <= a,
                th@ == (State { wpc: (if tid < 16 { 2 * i } else { 4 * i }) as nat, ..old(th)@ }),
            decreases a - i,
        {
            let mut j: u32 = 0;
            while j < b
                invariant
                    j <= b,
                    i < a,
                    th@ == (State { wpc: (if tid < 16 { 2 * i + j } else { 4 * i + j }) as nat, ..old(th)@ }),
                decreases b - j,
            {
                let count = th.reduce_sum(1); //~ ERROR[pass]
                let slot = if tid < 16 { 2 * i + j } else { 4 * i + j };
                self.result.write(slot * 32 + tid, count, th);
                j += 1;
            }
            i += 1;
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let result = dev.alloc(128);
    let k = Skew { result };
    launch(&mut dev, &k, 32);
}

} // verus!
