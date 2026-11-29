// B7  a warp primitive under thread-dependent control  -> rejected, for participation
//
//   __global__ void guarded_syncwarp() { if (threadIdx.x < 16) { __syncwarp(); } }
//
// (AST kernel `guarded_syncwarp` of drf/test/test_subgroup_uniformity.ml, with bound 16.)
// The branch guards a warp primitive, so its condition is declared with `uniform_warp`.
// No warp schedule can agree with `tid < 16` for every lane: the guard is rejected.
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

    // what lanes 0..15 do; lanes 16..31 cannot follow it
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Guard(true), WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for GuardedSyncwarp {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let tid = th.thread_idx();
        if th.uniform_warp(tid < 16) { //~ ERROR[participation]
            th.sync_warp();
        }
    }
}

} // verus!
