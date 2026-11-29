// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// G3  GAP EXHIBIT at block level: examples/barrier_div/convergent-if.cu. Expected: rejected.
//     Verus + gpu.rs ALONE VERIFY IT; only the lint rejects it.
//
//   __global__ void k() {
//     if (threadIdx.x < 17) { __syncthreads(); } else { __syncthreads(); }
//   }
//
// faial-sync reports barrier-div and missing-participants for this file (the two barriers
// are different sites, each reached by part of the block); faial-sync-sym accepts it.
// Every thread executes one block barrier, so the block schedule [Sync] is followed.
// lint.py (rule D1) rejects both calls: a block barrier under an undeclared guard.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ConvergentIf {}

impl Protocol for ConvergentIf {
    open spec fn pre(&self, l: Launch) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for ConvergentIf {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid < 17 {
            th.sync_threads(); //~ ERROR[pass]
        } else {
            th.sync_threads(); //~ ERROR[pass]
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let k = ConvergentIf {  };
    launch(&mut dev, &k, 32);
}

} // verus!
