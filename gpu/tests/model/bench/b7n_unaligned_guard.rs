// B7n  B7u without the fact n % 32 == 0  -> rejected, for participation
//
//   int i0 = blockDim.x*blockIdx.x + threadIdx.x;
//   if (i0 < n) { <warp primitive> }
//
// with the launch fact blockDim.x % 32 == 0 ONLY (the fact n % 32 == 0 is dropped).
// (drf/test/test_subgroup_uniformity.ml:147-164, 217-235; the llama.cpp "aligned early exit").
// Without n % 32 == 0 a warp may straddle n: its lanes disagree on `i0 < n`, and no
// lane-independent schedule entry can equal the guard. Rejected at the guard.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct AlignedGuard {
    pub n: u32,
    pub out: Buf,
}

impl Protocol for AlignedGuard {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim % 32 == 0
        &&& l.bdim * l.bidx + l.bdim <= 0xffff_ffff
        &&& self.n <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == l.bdim * l.bidx + tid && i < self.n
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.bdim * l.bidx + 32 * warp < self.n {
            seq![WarpEv::Guard(true), WarpEv::Reduce]
        } else {
            seq![WarpEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for AlignedGuard {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let i0 = th.block_dim() * th.block_idx() + th.thread_idx();
        proof {
            // blockDim.x*blockIdx.x is a multiple of 32
            let l = th@.launch;
            let q = l.bdim / 32;
            assert(l.bdim * l.bidx == 32 * (q * l.bidx)) by (nonlinear_arith)
                requires
                    l.bdim == 32 * q,
            ;
        }
        if th.uniform_warp(i0 < self.n) { //~ ERROR[participation]
            let s = th.reduce_sum(i0);
            self.out.write(i0, s, th);
        }
    }
}

} // verus!
