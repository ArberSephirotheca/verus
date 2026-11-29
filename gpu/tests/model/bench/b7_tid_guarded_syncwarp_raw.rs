// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// B7-raw  the same kernel as B7 written WITHOUT declaring the guard  -> rejected, for participation
//
//   __global__ void guarded_syncwarp() { if (threadIdx.x < 16) { __syncwarp(); } }
//
// Here the programmer "forgets" uniform_warp. The library still catches it: the warp
// schedule has no lane parameter, and lanes 16..31 finish without executing the __syncwarp
// that the schedule promises. (lint.py also rejects this file: a warp primitive under an
// undeclared guard.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct GuardedSyncwarp {}

impl Protocol for GuardedSyncwarp {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for GuardedSyncwarp {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let tid = th.thread_idx();
        if tid < 16 {
            th.sync_warp(); //~ ERROR[pass]
        }
    }
}

} // verus!
